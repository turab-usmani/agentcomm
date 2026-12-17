"""Dynamic GPU hardware profiler, FP16 safety check, and cross-GPU resumable checkpointing.

Follows Research Plan v4:
- Auto-detects T4 / L4 / A100 / G4 (aborts loudly on CPU or TPU).
- Locks effective batch size == 16 across all GPU tiers.
- Enforces Qwen3-4B guard (never run on VRAM < 20 GB).
- Provides strict T4-only FP32 fallback ladder for Qwen3-1.7B if FP16 fails finite check.
- Provides FP16 finite-logit/gradient + greedy-agreement smoke diagnostic.
- Provides atomic FP32 Drive checkpointing (every 10-15 min) and JSONL result logging.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import torch


EFFECTIVE_BATCH_SIZE = 16


@dataclass
class HardwareProfile:
    gpu_name: str
    gpu_tier: str  # "T4", "L4", "A100", "G4", or "OTHER_CUDA"
    compute_capability: Tuple[int, int]
    vram_gb: float
    system_ram_gb: float
    model_dtype_str: str  # "float16", "bfloat16", "float32"
    trainable_dtype_str: str  # always "float32"
    use_grad_scaler: bool
    grad_checkpointing: bool
    attn_implementation: str
    sdpa_backends: List[str]
    micro_batch_size: int
    grad_accum_steps: int
    eval_batch_size: int
    use_vllm: bool
    fp32_fallback: bool = False

    @property
    def model_dtype(self) -> torch.dtype:
        return {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[self.model_dtype_str]

    @property
    def trainable_dtype(self) -> torch.dtype:
        return torch.float32

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["compute_capability"] = list(self.compute_capability)
        d["effective_batch_size"] = self.micro_batch_size * self.grad_accum_steps
        return d


def _check_not_tpu_or_cpu() -> None:
    """Abort loudly if running on TPU or without CUDA."""
    tpu_env_vars = ("COLAB_TPU_ADDR", "TPU_NAME", "XRT_TPU_CONFIG")
    for var in tpu_env_vars:
        if os.environ.get(var):
            raise RuntimeError(
                f"ABORT: TPU environment detected ({var}={os.environ.get(var)}). "
                "TPUs (v5e-1, v6e-1) are strictly excluded in Research Plan v4. "
                "Switch Colab runtime to an NVIDIA GPU (T4, L4, A100, or G4)."
            )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "ABORT: No CUDA GPU detected. CPU-only execution is not permitted. "
            "Enable an NVIDIA GPU runtime (T4, L4, A100, or G4) in Colab."
        )


_LARGE_MODEL_RE = re.compile(r"(?<![\d.])(?:4|7|8|14|32|70)b\b", flags=re.IGNORECASE)


def _is_4b_plus_model(model_name: Optional[str]) -> bool:
    """Return True if model_name denotes a 4B+ parameter model (avoids matching '1.7B' as '7B')."""
    return bool(model_name and _LARGE_MODEL_RE.search(model_name))


def guard_model_vram(model_name: str, profile: HardwareProfile) -> None:
    """Abort loudly if a 4B+ model is accidentally launched on a <20 GB GPU (e.g. T4)."""
    if _is_4b_plus_model(model_name) and profile.vram_gb < 20.0:
        raise RuntimeError(
            f"ABORT: Model '{model_name}' requires >=20 GB VRAM (L4/A100/G4). "
            f"Detected {profile.gpu_name} ({profile.vram_gb:.1f} GB). "
            "Per Research Plan v4, Qwen3-4B must NEVER run on T4."
        )


def detect_hardware(model_name: Optional[str] = None) -> HardwareProfile:
    """Auto-detect CUDA GPU and return locked HardwareProfile (effective batch == 16)."""
    _check_not_tpu_or_cpu()

    device_idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device_idx)
    gpu_name = props.name
    cc = (props.major, props.minor)
    vram_gb = props.total_memory / (1024 ** 3)
    system_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    name_upper = gpu_name.upper()

    is_4b = _is_4b_plus_model(model_name)

    if "T4" in name_upper or (cc == (7, 5) and vram_gb < 20.0):
        profile = HardwareProfile(
            gpu_name=gpu_name,
            gpu_tier="T4",
            compute_capability=cc,
            vram_gb=round(vram_gb, 2),
            system_ram_gb=round(system_ram_gb, 2),
            model_dtype_str="float16",
            trainable_dtype_str="float32",
            use_grad_scaler=True,
            grad_checkpointing=True,
            attn_implementation="sdpa",
            sdpa_backends=["mem_efficient", "math"],
            micro_batch_size=4,
            grad_accum_steps=4,
            eval_batch_size=32,
            use_vllm=False,
        )
    elif "L4" in name_upper or (cc == (8, 9) and 20.0 <= vram_gb < 32.0):
        profile = HardwareProfile(
            gpu_name=gpu_name,
            gpu_tier="L4",
            compute_capability=cc,
            vram_gb=round(vram_gb, 2),
            system_ram_gb=round(system_ram_gb, 2),
            model_dtype_str="bfloat16",
            trainable_dtype_str="float32",
            use_grad_scaler=False,
            grad_checkpointing=True,
            attn_implementation="sdpa",
            sdpa_backends=["flash", "mem_efficient"],
            micro_batch_size=8,
            grad_accum_steps=2,
            eval_batch_size=64,
            use_vllm=False,
        )
    elif (
        "RTX PRO 6000" in name_upper
        or "BLACKWELL" in name_upper
        or "G4" in name_upper
        or vram_gb >= 85.0
    ):
        profile = HardwareProfile(
            gpu_name=gpu_name,
            gpu_tier="G4",
            compute_capability=cc,
            vram_gb=round(vram_gb, 2),
            system_ram_gb=round(system_ram_gb, 2),
            model_dtype_str="bfloat16",
            trainable_dtype_str="float32",
            use_grad_scaler=False,
            grad_checkpointing=is_4b,
            attn_implementation="sdpa",
            sdpa_backends=["flash", "mem_efficient"],
            micro_batch_size=16,
            grad_accum_steps=1,
            eval_batch_size=128 if is_4b else 256,
            use_vllm=True,
        )
    elif "A100" in name_upper or (cc == (8, 0) and vram_gb >= 35.0):
        profile = HardwareProfile(
            gpu_name=gpu_name,
            gpu_tier="A100",
            compute_capability=cc,
            vram_gb=round(vram_gb, 2),
            system_ram_gb=round(system_ram_gb, 2),
            model_dtype_str="bfloat16",
            trainable_dtype_str="float32",
            use_grad_scaler=False,
            grad_checkpointing=is_4b,
            attn_implementation="sdpa",
            sdpa_backends=["flash", "mem_efficient"],
            micro_batch_size=16,
            grad_accum_steps=1,
            eval_batch_size=128,
            use_vllm=True,
        )
    else:
        supports_bf16 = cc[0] >= 8
        micro_bs = 16 if vram_gb >= 35.0 else (8 if vram_gb >= 20.0 else 4)
        profile = HardwareProfile(
            gpu_name=gpu_name,
            gpu_tier="OTHER_CUDA",
            compute_capability=cc,
            vram_gb=round(vram_gb, 2),
            system_ram_gb=round(system_ram_gb, 2),
            model_dtype_str="bfloat16" if supports_bf16 else "float16",
            trainable_dtype_str="float32",
            use_grad_scaler=not supports_bf16,
            grad_checkpointing=vram_gb < 35.0 or is_4b,
            attn_implementation="sdpa",
            sdpa_backends=["flash", "mem_efficient"] if supports_bf16 else ["mem_efficient", "math"],
            micro_batch_size=micro_bs,
            grad_accum_steps=EFFECTIVE_BATCH_SIZE // micro_bs,
            eval_batch_size=64 if vram_gb >= 20.0 else 32,
            use_vllm=vram_gb >= 35.0,
        )

    assert profile.micro_batch_size * profile.grad_accum_steps == EFFECTIVE_BATCH_SIZE, (
        f"Effective batch size must be {EFFECTIVE_BATCH_SIZE}, got "
        f"{profile.micro_batch_size} * {profile.grad_accum_steps}"
    )

    if model_name:
        guard_model_vram(model_name, profile)

    return profile


def apply_t4_fp32_fallback(profile: HardwareProfile) -> HardwareProfile:
    """Strict T4-only fallback ladder: frozen FP32 (~6.8 GB for 1.7B), no 4-bit/8-bit."""
    updated = dataclasses.replace(
        profile,
        model_dtype_str="float32",
        use_grad_scaler=False,
        grad_checkpointing=True,
        micro_batch_size=2,
        grad_accum_steps=8,
        eval_batch_size=16,
        fp32_fallback=True,
    )
    assert updated.micro_batch_size * updated.grad_accum_steps == EFFECTIVE_BATCH_SIZE
    return updated


def configure_sdpa(profile: HardwareProfile) -> None:
    """Configure PyTorch SDPA backends according to the active hardware profile."""
    if not torch.cuda.is_available():
        return
    use_flash = "flash" in profile.sdpa_backends
    use_mem = "mem_efficient" in profile.sdpa_backends
    use_math = "math" in profile.sdpa_backends or True  # keep math as safe fallback
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(use_flash)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(use_mem)
    if hasattr(torch.backends.cuda, "enable_math_sdp"):
        torch.backends.cuda.enable_math_sdp(use_math)


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, Torch, and CUDA RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_paths(drive_root: str = "/content/drive/MyDrive/latent_comm") -> Dict[str, Path]:
    """Return canonical local and Drive paths (falls back to ./outputs off Colab)."""
    is_colab = Path("/content").exists()
    drive_mounted = Path("/content/drive/MyDrive").exists()

    if is_colab:
        hf_cache = Path("/content/hf_cache")
        local_cache = Path("/content/cache")
    else:
        hf_cache = Path("./hf_cache").resolve()
        local_cache = Path("./cache").resolve()

    if drive_mounted:
        persist_root = Path(drive_root)
    else:
        persist_root = Path("./outputs").resolve()

    paths = {
        "hf_cache": hf_cache,
        "local_cache": local_cache,
        "persist_root": persist_root,
        "data_dir": persist_root / "data",
        "checkpoints_dir": persist_root / "checkpoints",
        "results_dir": persist_root / "results",
        "messages_cache_dir": persist_root / "message_cache",
        "drive_mounted": drive_mounted,
    }
    for k, v in paths.items():
        if isinstance(v, Path):
            v.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    return paths


def print_environment_banner(profile: HardwareProfile) -> None:
    """Print standardized first-cell environment summary."""
    import transformers

    paths = get_paths()
    print("=" * 72)
    print("LATENT COMM (v4) — ENVIRONMENT & HARDWARE PROFILE")
    print("=" * 72)
    print(f"GPU:            {profile.gpu_name} (tier={profile.gpu_tier}, SM {profile.compute_capability[0]}.{profile.compute_capability[1]})")
    print(f"VRAM:           {profile.vram_gb:.2f} GB")
    print(f"System RAM:     {profile.system_ram_gb:.2f} GB {'(High-RAM OK)' if profile.system_ram_gb >= 40 else '(WARNING: <40 GB RAM)'}")
    print(f"PyTorch:        {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Transformers:   {transformers.__version__}")
    print(f"Drive mounted:  {paths['drive_mounted']} -> {paths['persist_root']}")
    print(f"HF cache:       {paths['hf_cache']} (local disk)")
    print("-" * 72)
    print(
        f"Profile:        model_dtype={profile.model_dtype_str} | trainable={profile.trainable_dtype_str} | "
        f"GradScaler={profile.use_grad_scaler} | grad_ckpt={profile.grad_checkpointing}"
    )
    print(
        f"Batching:       micro_batch={profile.micro_batch_size} x grad_accum={profile.grad_accum_steps} "
        f"= {profile.micro_batch_size * profile.grad_accum_steps} (locked) | eval_batch={profile.eval_batch_size}"
    )
    print(
        f"Attention/Gen:  attn={profile.attn_implementation} ({','.join(profile.sdpa_backends)}) | "
        f"vLLM={profile.use_vllm} | fp32_fallback={profile.fp32_fallback}"
    )
    print("=" * 72)


def compute_config_hash(config: Dict[str, Any]) -> str:
    """Deterministic short SHA-256 hash of a config dict."""
    canonical = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append a single JSON record to a JSONL file safely."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def save_checkpoint(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically save an FP32 trainable checkpoint (never frozen LLM weights)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = dict(payload)
    payload["rng_python"] = random.getstate()
    payload["rng_numpy"] = np.random.get_state()
    payload["rng_torch"] = torch.get_rng_state()
    if torch.cuda.is_available():
        payload["rng_cuda"] = torch.cuda.get_rng_state_all()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: Path, restore_rng: bool = True) -> Optional[Dict[str, Any]]:
    """Load an FP32 checkpoint if it exists and optionally restore RNG states."""
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if restore_rng:
        if "rng_python" in payload:
            random.setstate(payload["rng_python"])
        if "rng_numpy" in payload:
            np.random.set_state(payload["rng_numpy"])
        if "rng_torch" in payload:
            torch.set_rng_state(payload["rng_torch"])
        if torch.cuda.is_available() and "rng_cuda" in payload:
            try:
                torch.cuda.set_rng_state_all(payload["rng_cuda"])
            except Exception:
                pass
    return payload


class TimeBasedCheckpointer:
    """Handles periodic Drive checkpointing (every 10-15 min) and 5-min ETA logging."""

    def __init__(
        self,
        checkpoint_path: Path,
        save_interval_minutes: float = 12.0,
        eta_interval_minutes: float = 5.0,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.save_interval_sec = save_interval_minutes * 60.0
        self.eta_interval_sec = eta_interval_minutes * 60.0
        now = time.time()
        self.start_time = now
        self.last_save_time = now
        self.last_eta_time = now

    def should_save(self) -> bool:
        return (time.time() - self.last_save_time) >= self.save_interval_sec

    def mark_saved(self) -> None:
        self.last_save_time = time.time()

    def maybe_log_eta(self, current_step: int, total_steps: int, extra: str = "") -> None:
        now = time.time()
        if (now - self.last_eta_time) < self.eta_interval_sec:
            return
        self.last_eta_time = now
        elapsed = now - self.start_time
        if current_step > 0:
            rate = current_step / max(elapsed, 1e-6)
            remaining_sec = (total_steps - current_step) / max(rate, 1e-6)
            eta_str = f"{remaining_sec / 60.0:.1f} min"
        else:
            eta_str = "estimating..."
        print(
            f"[ETA] step {current_step}/{total_steps} ({100.0 * current_step / max(total_steps, 1):.1f}%) | "
            f"elapsed={elapsed / 60.0:.1f}m | remaining={eta_str}"
            + (f" | {extra}" if extra else "")
        )


def log_model_config_summary(model_name: str, config: Any) -> Dict[str, Any]:
    """Extract and return key architectural parameters strictly from config.json."""
    hidden_size = getattr(config, "hidden_size", None)
    num_hidden_layers = getattr(config, "num_hidden_layers", None)
    num_attention_heads = getattr(config, "num_attention_heads", None)
    num_key_value_heads = getattr(config, "num_key_value_heads", num_attention_heads)
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None and hidden_size and num_attention_heads:
        head_dim = hidden_size // num_attention_heads
    tie_word_embeddings = getattr(config, "tie_word_embeddings", None)
    vocab_size = getattr(config, "vocab_size", None)
    return {
        "model_name": model_name,
        "hidden_size": hidden_size,
        "num_hidden_layers": num_hidden_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "tie_word_embeddings": tie_word_embeddings,
        "vocab_size": vocab_size,
    }


SANITY_PROBES_10 = [
    "Entity: Alice; color: red; city: Tokyo; code: 1042. What is Alice's color? Answer:",
    "Entity: Bob; color: blue; city: Paris; code: 1831. What is Bob's city? Answer:",
    "Entity: Carol; color: green; city: Lima; code: 1999. What is Carol's code? Answer:",
    "John has 5 apples and buys 7 more apples. How many apples does John have? Answer:",
    "A train travels 60 miles per hour for 3 hours. How many miles does it travel? Answer:",
    "Sara had 24 stickers and gave 9 away. How many stickers remain? Answer:",
    "There are 4 boxes with 8 pencils in each box. Total pencils? Answer:",
    "If 3 notebooks cost 12 dollars, how much does 1 notebook cost? Answer:",
    "Entity: David; color: gold; city: Oslo; code: 1205. What is David's city? Answer:",
    "A baker baked 30 cookies and sold 18. How many cookies are left? Answer:",
]


def run_fp16_safety_check(
    model_name: str,
    profile: HardwareProfile,
    max_new_tokens: int = 16,
) -> Dict[str, Any]:
    """Run Stage 0 numerical safety diagnostic for FP16/BF16 vs FP32.

    Checks:
    1. Zero NaN/Inf logits under profile.model_dtype (e.g., fp16 on T4).
    2. Zero NaN/Inf gradients through an fp32 dummy soft-token interface + GradScaler.
    3. Greedy output agreement with fp32 on 10 sanity probes.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    guard_model_vram(model_name, profile)
    configure_sdpa(profile)
    paths = get_paths()

    print(f"\n[Safety Check] Running numerical check for {model_name} on {profile.gpu_name} ({profile.model_dtype_str})...")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(paths["hf_cache"]))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 1. Profile dtype forward + backward with fp32 interface
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=profile.model_dtype,
        attn_implementation=profile.attn_implementation,
        cache_dir=str(paths["hf_cache"]),
    ).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg_summary = log_model_config_summary(model_name, model.config)
    hidden_size = cfg_summary["hidden_size"]

    inputs = tokenizer(SANITY_PROBES_10, return_tensors="pt", padding=True).to("cuda")

    with torch.no_grad():
        out_low = model(**inputs)
        logits_low = out_low.logits.float().cpu()
        nan_inf_logits = bool((~torch.isfinite(logits_low)).any().item())

        gen_low = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        texts_low = tokenizer.batch_decode(gen_low[:, prompt_len:], skip_special_tokens=True)

    # Dummy FP32 soft-token interface backward check (realistic CE loss + norm-matched soft tokens)
    soft_proj = torch.nn.Linear(64, hidden_size, dtype=torch.float32, device="cuda")
    optimizer = torch.optim.AdamW(soft_proj.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=profile.use_grad_scaler)
    dummy_z = torch.randn(2, 4, 64, dtype=torch.float32, device="cuda")
    embed_layer = model.get_input_embeddings()
    base_embeds = embed_layer(inputs["input_ids"][:2])
    target_norm = base_embeds.float().norm(dim=-1).mean().clamp(min=1e-4)
    raw_soft = soft_proj(dummy_z)
    soft_tokens = (
        raw_soft / raw_soft.norm(dim=-1, keepdim=True).clamp(min=1e-6) * target_norm
    ).to(profile.model_dtype)
    combined_embeds = torch.cat([soft_tokens, base_embeds], dim=1)
    comb_mask = torch.cat(
        [
            torch.ones(2, 4, dtype=inputs["attention_mask"].dtype, device="cuda"),
            inputs["attention_mask"][:2],
        ],
        dim=1,
    )
    out_bwd = model(inputs_embeds=combined_embeds, attention_mask=comb_mask)
    # Standard next-token cross-entropy on the final 4 prompt tokens (matches real training)
    shift_logits = out_bwd.logits[:, -5:-1, :].float().reshape(-1, out_bwd.logits.size(-1))
    shift_labels = inputs["input_ids"][:2, -4:].reshape(-1)
    loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels)
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nan_inf_grads = any(
        (p.grad is None) or bool((~torch.isfinite(p.grad)).any().item())
        for p in soft_proj.parameters()
    )

    peak_vram_low_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del model, soft_proj, out_low, out_bwd
    torch.cuda.empty_cache()

    # 2. FP32 reference check (on GPU if it fits, else CPU for 10 probes)
    print(f"[Safety Check] Running FP32 reference on 10 probes for {model_name}...")
    fp32_device = "cuda" if profile.vram_gb >= 14.0 else "cpu"
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        cache_dir=str(paths["hf_cache"]),
    ).to(fp32_device)
    model_fp32.eval()
    inputs_fp32 = {k: v.to(fp32_device) for k, v in inputs.items()}
    with torch.no_grad():
        logits_fp32 = model_fp32(**inputs_fp32).logits.cpu()
        gen_fp32 = model_fp32.generate(
            **inputs_fp32,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        texts_fp32 = tokenizer.batch_decode(gen_fp32[:, prompt_len:], skip_special_tokens=True)

    del model_fp32
    torch.cuda.empty_cache()

    max_logit_diff = float((logits_low - logits_fp32).abs().max().item())
    mean_logit_diff = float((logits_low - logits_fp32).abs().mean().item())
    agreements = sum(a.strip() == b.strip() for a, b in zip(texts_low, texts_fp32))
    agreement_rate = agreements / len(SANITY_PROBES_10)

    passed = (not nan_inf_logits) and (not nan_inf_grads) and (agreement_rate >= 0.8)
    recommendation = (
        f"{profile.model_dtype_str}_ok"
        if passed
        else "fp16_unstable_use_bf16_or_t4_fp32_fallback"
    )

    result = {
        "model_name": model_name,
        "gpu_name": profile.gpu_name,
        "gpu_tier": profile.gpu_tier,
        "tested_dtype": profile.model_dtype_str,
        "passed": passed,
        "nan_inf_logits": nan_inf_logits,
        "nan_inf_grads": nan_inf_grads,
        "greedy_agreement_rate": round(agreement_rate, 3),
        "greedy_agreements": f"{agreements}/{len(SANITY_PROBES_10)}",
        "max_logit_diff": round(max_logit_diff, 5),
        "mean_logit_diff": round(mean_logit_diff, 5),
        "peak_vram_gb": round(peak_vram_low_gb, 2),
        "recommendation": recommendation,
        "config_summary": cfg_summary,
    }
    print(f"[Safety Check] Result: {json.dumps(result, indent=2)}")
    return result
