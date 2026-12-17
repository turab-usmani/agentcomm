"""Single-model loader and packed FP16 sender hidden-state cacher (Research Plan v4).

Key engineering rules:
- Loads ONE frozen LLM object per run (homogeneous pairs reuse it; cross-family E2
  loads pre-cached sender hidden states from RAM and only holds frozen receiver in VRAM).
- Extracts multiple layers (e.g. 'last' and 'two_thirds') in a single forward pass.
- Stores ragged hidden states packed as (states [total_tokens, d_src] FP16, offsets [N+1])
  with zero padding waste -> fits easily in 50 GB High-RAM.
- Saves to fast local /content/cache/ and backs up to Drive automatically if size <= 8 GB.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.hardware import (
    HardwareProfile,
    apply_t4_fp32_fallback,
    configure_sdpa,
    detect_hardware,
    get_paths,
    guard_model_vram,
    log_model_config_summary,
)


def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_layer_index(num_hidden_layers: int, layer_spec: str) -> int:
    """Map layer spec ('last', 'two_thirds', or int string) to hidden_states index [0..L]."""
    spec = str(layer_spec).strip().lower()
    if spec == "last":
        return num_hidden_layers
    if spec == "two_thirds":
        return max(1, min(num_hidden_layers, int(round(num_hidden_layers * 2.0 / 3.0))))
    idx = int(spec)
    if idx < 0:
        idx = num_hidden_layers + 1 + idx
    assert 0 <= idx <= num_hidden_layers, f"Layer index {idx} out of range [0, {num_hidden_layers}]"
    return idx


def get_hidden_cache_paths(model_name: str, split_key: str, layer_spec: str) -> Tuple[Path, Path]:
    """Return (local_path, drive_backup_path) for a cached hidden-state file."""
    paths = get_paths()
    fname = f"{_safe_name(model_name)}__{split_key}__{layer_spec}.pt"
    local_dir = paths["local_cache"] / "hidden_states"
    drive_dir = paths["persist_root"] / "hidden_cache"
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir.mkdir(parents=True, exist_ok=True)
    return local_dir / fname, drive_dir / fname


def load_frozen_backbone(
    model_name: str,
    profile: HardwareProfile,
    force_fp32: bool = False,
    enable_grad_checkpointing: bool = False,
) -> Tuple[Any, Any, HardwareProfile, Dict[str, Any]]:
    """Load ONE frozen CausalLM + tokenizer cleanly into VRAM."""
    guard_model_vram(model_name, profile)
    active_profile = apply_t4_fp32_fallback(profile) if force_fp32 else profile
    configure_sdpa(active_profile)
    paths = get_paths()

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(paths["hf_cache"]))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=active_profile.model_dtype,
        attn_implementation=active_profile.attn_implementation,
        cache_dir=str(paths["hf_cache"]),
    ).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    if enable_grad_checkpointing and active_profile.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    cfg_summary = log_model_config_summary(model_name, model.config)
    return model, tokenizer, active_profile, cfg_summary


def unload_backbone(model: Any) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_split_files(data_dir: Path, task: str, smoke: bool = False) -> Dict[str, Path]:
    """Return mapping of split_key -> jsonl path for a task ('t1' or 't2')."""
    if task == "t1":
        d = data_dir / ("t1_smoke" if smoke else "t1")
        prefix = "t1_smoke" if smoke else "t1"
        return {
            f"{prefix}_train": d / "t1_train.jsonl",
            f"{prefix}_val": d / "t1_val.jsonl",
            f"{prefix}_test_N4": d / "t1_test_N4.jsonl",
            f"{prefix}_test_N8": d / "t1_test_N8.jsonl",
            f"{prefix}_test_N16": d / "t1_test_N16.jsonl",
        }
    if task == "t2":
        d = data_dir / ("t2_smoke" if smoke else "t2")
        prefix = "t2_smoke" if smoke else "t2"
        return {
            f"{prefix}_train": d / "t2_train.jsonl",
            f"{prefix}_val": d / "t2_val.jsonl",
            f"{prefix}_test": d / "t2_test.jsonl",
        }
    raise ValueError(f"Unknown task: {task}")


@torch.no_grad()
def cache_sender_hidden_states(
    model_name: str,
    split_key: str,
    rows: List[Dict[str, Any]],
    layer_specs: Sequence[str],
    profile: HardwareProfile,
    model: Any = None,
    tokenizer: Any = None,
    force_recompute: bool = False,
    drive_backup_max_gb: float = 8.0,
) -> Dict[str, Path]:
    """Pre-compute and pack FP16 sender hidden states for one split across `layer_specs`."""
    needed_specs: List[str] = []
    result_paths: Dict[str, Path] = {}

    for spec in layer_specs:
        local_p, drive_p = get_hidden_cache_paths(model_name, split_key, spec)
        if not force_recompute:
            if local_p.exists():
                result_paths[spec] = local_p
                continue
            if drive_p.exists():
                print(f"[Cache] Restoring {split_key} ({spec}) from Drive -> {local_p}")
                shutil.copy2(drive_p, local_p)
                result_paths[spec] = local_p
                continue
        needed_specs.append(spec)

    if not needed_specs:
        return result_paths

    owns_model = model is None
    if owns_model:
        model, tokenizer, profile, cfg_summary = load_frozen_backbone(model_name, profile)
    else:
        cfg_summary = log_model_config_summary(model_name, model.config)

    num_layers = int(cfg_summary["num_hidden_layers"])
    hidden_size = int(cfg_summary["hidden_size"])
    layer_indices = {spec: resolve_layer_index(num_layers, spec) for spec in needed_specs}

    # Right-pad for clean unpadded hidden-state extraction
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "right"

    chunks: Dict[str, List[torch.Tensor]] = {spec: [] for spec in needed_specs}
    lengths: List[int] = []
    ids: List[str] = [r["id"] for r in rows]

    t0 = time.time()
    bs = profile.eval_batch_size
    for start in tqdm(range(0, len(rows), bs), desc=f"Cache {split_key} ({','.join(needed_specs)})"):
        batch_rows = rows[start : start + bs]
        texts = [r["sender_context"] for r in batch_rows]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        attn_mask = enc["attention_mask"]
        seq_lens = attn_mask.sum(dim=1).tolist()
        lengths.extend([int(x) for x in seq_lens])

        outputs = model(
            input_ids=enc["input_ids"],
            attention_mask=attn_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        all_hs = outputs.hidden_states
        for spec in needed_specs:
            hs_layer = all_hs[layer_indices[spec]]  # [B, T, d]
            # Unpad and move to CPU FP16 immediately
            for i, sl in enumerate(seq_lens):
                chunks[spec].append(hs_layer[i, :sl, :].to(dtype=torch.float16, device="cpu"))
        del outputs, all_hs, enc

    tokenizer.padding_side = orig_pad_side
    if owns_model:
        unload_backbone(model)

    offsets = torch.zeros(len(rows) + 1, dtype=torch.int64)
    offsets[1:] = torch.cumsum(torch.tensor(lengths, dtype=torch.int64), dim=0)

    for spec in needed_specs:
        packed = torch.cat(chunks[spec], dim=0).contiguous()  # [total_tokens, d]
        local_p, drive_p = get_hidden_cache_paths(model_name, split_key, spec)
        payload = {
            "states": packed,
            "offsets": offsets,
            "ids": ids,
            "meta": {
                "model_name": model_name,
                "split_key": split_key,
                "layer_spec": spec,
                "layer_idx": layer_indices[spec],
                "hidden_size": hidden_size,
                "n_items": len(rows),
                "total_tokens": int(packed.shape[0]),
            },
        }
        torch.save(payload, local_p)
        size_gb = local_p.stat().st_size / (1024 ** 3)
        print(
            f"[Cache] Saved {split_key} ({spec}, L={layer_indices[spec]}) -> {local_p.name} "
            f"({size_gb:.3f} GB, {time.time() - t0:.1f}s)"
        )
        paths = get_paths()
        if paths["drive_mounted"] and size_gb <= drive_backup_max_gb:
            shutil.copy2(local_p, drive_p)
            print(f"[Cache] Backed up to Drive ({size_gb:.3f} GB <= {drive_backup_max_gb} GB): {drive_p}")
        result_paths[spec] = local_p
        del packed, payload

    return result_paths


class CachedHiddenStateDataset(Dataset):
    """In-RAM dataset of pre-cached FP16 sender hidden states + task metadata."""

    def __init__(self, rows: List[Dict[str, Any]], cache_path: Path) -> None:
        self.rows = rows
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.states: torch.Tensor = payload["states"]  # [total_tokens, d_src] FP16
        self.offsets: torch.Tensor = payload["offsets"]  # [N + 1] int64
        self.meta: Dict[str, Any] = payload["meta"]
        cached_ids = payload["ids"]
        assert len(cached_ids) == len(rows), (
            f"Cache length mismatch: {len(cached_ids)} cached vs {len(rows)} rows"
        )
        assert cached_ids[0] == rows[0]["id"] and cached_ids[-1] == rows[-1]["id"], (
            "Cache ID alignment mismatch!"
        )
        self.hidden_size: int = int(self.meta["hidden_size"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        s = int(self.offsets[idx].item())
        e = int(self.offsets[idx + 1].item())
        return self.states[s:e], self.rows[idx]


def collate_hidden_states(
    batch: List[Tuple[torch.Tensor, Dict[str, Any]]],
) -> Tuple[torch.Tensor, torch.Tensor, List[Dict[str, Any]]]:
    """Pad variable-length sender hidden states to [B, T_max, d_src] + valid boolean mask."""
    states_list = [b[0] for b in batch]
    items = [b[1] for b in batch]
    bs = len(states_list)
    d_src = states_list[0].shape[-1]
    max_t = max(s.shape[0] for s in states_list)

    padded = torch.zeros((bs, max_t, d_src), dtype=states_list[0].dtype)
    valid_mask = torch.zeros((bs, max_t), dtype=torch.bool)
    for i, s in enumerate(states_list):
        t = s.shape[0]
        padded[i, :t] = s
        valid_mask[i, :t] = True
    return padded, valid_mask, items


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-cache FP16 sender hidden states.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tasks", nargs="+", default=["t2", "t1"], choices=["t1", "t2"])
    parser.add_argument("--layers", nargs="+", default=["last", "two_thirds"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    profile = detect_hardware(args.model)
    paths = get_paths()
    model, tokenizer, profile, _ = load_frozen_backbone(args.model, profile)
    try:
        for task in args.tasks:
            split_files = get_split_files(paths["data_dir"], task, smoke=args.smoke)
            for split_key, jsonl_path in split_files.items():
                if not jsonl_path.exists():
                    print(f"[Skip] Missing {jsonl_path}")
                    continue
                rows = read_jsonl(jsonl_path)
                cache_sender_hidden_states(
                    model_name=args.model,
                    split_key=split_key,
                    rows=rows,
                    layer_specs=args.layers,
                    profile=profile,
                    model=model,
                    tokenizer=tokenizer,
                    force_recompute=args.force,
                )
    finally:
        unload_backbone(model)


if __name__ == "__main__":
    main()
