"""Stage 0 Text Baselines (C0, C1, C2a, C2b, C2c, C2d) + Dual Bit Accounting + Diagnostics.

Implements Research Plan v4:
- Pairs:
    * qwen3_1.7b:       Qwen/Qwen3-1.7B -> Qwen/Qwen3-1.7B
    * llama3.2_1b:      meta-llama/Llama-3.2-1B-Instruct -> meta-llama/Llama-3.2-1B-Instruct
    * e2_qwen_to_llama: Qwen/Qwen3-1.7B -> meta-llama/Llama-3.2-1B-Instruct (strictly ONE model in VRAM at a time)
    * smoke:            Qwen/Qwen3-0.6B -> Qwen/Qwen3-0.6B
- Conditions:
    * C0:  No message (receiver only)
    * C1:  Full sender context as text (oracle)
    * C2a: Zero-shot query-unaware summary, B in {8, 16, 32, 64, 128}
    * C2b: Sender context truncated to first B tokens
    * C2c: Few-shot compressed text (3 in-context terse key-value examples), same budgets
    * C2d: Programmatic minimal schema text truncated to B tokens (T1 only)
- Diagnostics:
    * T2 Oracle Truncation Check: if >2% of C1 T2 generations hit max_new_tokens=256
      without a final answer, raise max_new_tokens to 384 for all T2 conditions.
    * T2 Number Recall Diagnostic: recall of sender numbers in receiver CoT + exact fidelity.
    * Hidden-state cache size estimator (GB in FP16) for 50 GB RAM / Drive planning.
    * Resumable message caching & JSONL result logging.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from bits import TextEntropyScorer, nominal_text_bits
from data.build_t2_gsm8k_split import extract_numbers, normalize_number
from utils.hardware import (
    HardwareProfile,
    append_jsonl,
    apply_t4_fp32_fallback,
    compute_config_hash,
    configure_sdpa,
    detect_hardware,
    get_paths,
    guard_model_vram,
    log_model_config_summary,
    set_seed,
)


PAIR_REGISTRY: Dict[str, Tuple[str, str]] = {
    "qwen3_1.7b": ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B"),
    "llama3.2_1b": ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-1B-Instruct"),
    "e2_qwen_to_llama": ("Qwen/Qwen3-1.7B", "meta-llama/Llama-3.2-1B-Instruct"),
    "smoke": ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
}

DEFAULT_BUDGETS = [8, 16, 32, 64, 128]
SMOKE_BUDGETS = [16, 64]


# ---------------------------------------------------------------------------
# Prompt Templates (Query-Unaware Sender & Concise Receiver)
# ---------------------------------------------------------------------------

T1_FEWSHOT_C2C = """Compress the following entity records into the shortest possible key-value summary preserving every entity's color, city, and code. Output ONLY the compressed text.

Example 1:
Input:
Entity: Alice; color: red; city: Tokyo; code: 1042
Entity: Bob; color: blue; city: Paris; code: 1831
Compressed:
Alice:red,Tokyo,1042;Bob:blue,Paris,1831

Example 2:
Input:
Entity: Carol; color: green; city: Lima; code: 1999
Entity: David; color: gold; city: Oslo; code: 1205
Compressed:
Carol:green,Lima,1999;David:gold,Oslo,1205

Example 3:
Input:
Entity: Elena; color: pink; city: Rome; code: 1500
Entity: Frank; color: teal; city: Baku; code: 1777
Compressed:
Elena:pink,Rome,1500;Frank:teal,Baku,1777

Now compress this input:
Input:
{context}
Compressed:"""

T2_FEWSHOT_C2C = """Compress the following math problem facts into the shortest possible terse key-value summary preserving EVERY number, entity, rate, and relationship. Do not solve or invent a question. Output ONLY the compressed facts.

Example 1:
Input:
Maria bought 4 packs of pencils with 12 pencils in each pack. She gave 9 pencils to her brother.
Compressed:
Maria: 4 packs * 12 pencils/pack; gave brother 9 pencils.

Example 2:
Input:
A bakery sells muffins for $3 each and bagels for $2 each. On Monday they sold 25 muffins and twice as many bagels.
Compressed:
muffin=$3, bagel=$2; Mon sold 25 muffins, bagels=2*25.

Example 3:
Input:
A train leaves at 60 mph for 2 hours, then slows to 45 mph for 3 hours.
Compressed:
leg1: 60mph * 2h; leg2: 45mph * 3h.

Now compress this input:
Input:
{context}
Compressed:"""


def build_sender_prompt(task: str, condition: str, sender_context: str, budget: int) -> str:
    if condition == "C2a":
        if task == "t1":
            return (
                f"Summarize all entity records below in at most {budget} tokens. "
                f"Preserve every entity's color, city, and code. Output only the summary.\n\n"
                f"{sender_context}"
            )
        return (
            f"Summarize all facts and numbers below in at most {budget} tokens. "
            f"Do not ask or answer a question; preserve every number and relationship. "
            f"Output only the summary.\n\n{sender_context}"
        )
    if condition == "C2c":
        template = T1_FEWSHOT_C2C if task == "t1" else T2_FEWSHOT_C2C
        return template.format(context=sender_context)
    raise ValueError(f"Unsupported generative sender condition: {condition}")


def build_receiver_prompt(task: str, message: Optional[str], receiver_question: str) -> str:
    if task == "t1":
        if message:
            return (
                f"Message from your collaborator:\n{message}\n\n"
                f"Question: {receiver_question}\n"
                f"Respond with ONLY the single requested value (just the color, city, or 4-digit code), nothing else."
            )
        return (
            f"Question: {receiver_question}\n"
            f"Respond with ONLY the single requested value (just the color, city, or 4-digit code), nothing else."
        )
    # T2: Split GSM8K
    if message:
        return (
            f"Message from your collaborator:\n{message}\n\n"
            f"Question: {receiver_question}\n"
            f"Solve step by step using the collaborator's facts, and end your response with '#### <number>'."
        )
    return (
        f"Question: {receiver_question}\n"
        f"Solve step by step and end your response with '#### <number>'."
    )


def format_chat_prompt(tokenizer: Any, user_text: str, model_name: str) -> str:
    """Apply chat template with Qwen3 enable_thinking=False strictly enforced."""
    messages = [{"role": "user", "content": user_text}]
    is_qwen3 = "qwen3" in model_name.lower()
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if is_qwen3:
            kwargs["enable_thinking"] = False
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(messages, **kwargs)
    return user_text


# ---------------------------------------------------------------------------
# Answer Extraction, EM, and Number Recall Diagnostic
# ---------------------------------------------------------------------------

def score_t1_em(prediction: str, gold: str) -> bool:
    """Check exact match for T1 (case-insensitive, stripped punctuation/prefix)."""
    gold_clean = gold.strip().lower()
    pred = prediction.strip()
    if not pred:
        return False
    # Direct normalized match
    pred_clean = re.sub(r"^[\s\"'`.,:;!?-]+|[\s\"'`.,:;!?-]+$", "", pred).lower()
    if pred_clean == gold_clean:
        return True
    # Check first line or after "Answer:" / "is "
    first_line = pred.splitlines()[0].strip()
    m = re.search(r"(?:answer\s*[:\-]|is\s+)([A-Za-z0-9]+)", first_line, flags=re.IGNORECASE)
    if m and m.group(1).strip().lower() == gold_clean:
        return True
    # Single-token extraction fallback if model wrote short phrase ending in answer
    tokens = re.findall(r"[A-Za-z0-9]+", first_line)
    if len(tokens) == 1 and tokens[0].lower() == gold_clean:
        return True
    return False


def extract_t2_predicted_number(prediction: str) -> Tuple[Optional[str], bool]:
    """Extract final numeric answer from T2 generation.

    Returns (canonical_number_or_None, has_explicit_marker).
    """
    m = re.search(r"####\s*\$?(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)", prediction)
    if m:
        return normalize_number(m.group(1)), True
    m2 = re.search(
        r"(?:final answer|answer is|total is)\s*[:=]?\s*\$?(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)",
        prediction,
        flags=re.IGNORECASE,
    )
    if m2:
        return normalize_number(m2.group(1)), True
    nums = extract_numbers(prediction)
    if nums:
        return nums[-1], False
    return None, False


def score_t2_item(
    prediction: str,
    gold: str,
    sender_numbers: Sequence[str],
    gen_token_count: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    """Compute EM, Number Recall, exact fidelity, and truncation flag for one T2 item."""
    pred_num, has_marker = extract_t2_predicted_number(prediction)
    em = pred_num is not None and pred_num == normalize_number(gold)
    # Truncation check: hit max_new_tokens AND failed to emit a final number marker
    hit_limit = gen_token_count >= max_new_tokens
    truncated_without_answer = bool(hit_limit and (not has_marker))

    # Number recall diagnostic
    gen_nums = set(extract_numbers(prediction))
    sender_set = [normalize_number(x) for x in sender_numbers if x]
    unique_sender = list(dict.fromkeys(sender_set))
    if unique_sender:
        hits = sum(1 for n in unique_sender if n in gen_nums)
        recall = hits / len(unique_sender)
        exact_fidelity = 1.0 if hits == len(unique_sender) else 0.0
    else:
        recall = 1.0
        exact_fidelity = 1.0

    return {
        "em": float(em),
        "pred_num": pred_num,
        "number_recall": recall,
        "exact_number_fidelity": exact_fidelity,
        "truncated_without_answer": float(truncated_without_answer),
    }


def bootstrap_ci95(values: Sequence[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    """95% percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


# ---------------------------------------------------------------------------
# Model Loading & Batched Generation
# ---------------------------------------------------------------------------

def load_frozen_llm(
    model_name: str,
    profile: HardwareProfile,
    force_fp32: bool = False,
) -> Tuple[Any, Any, HardwareProfile]:
    """Load one frozen CausalLM + tokenizer cleanly into VRAM."""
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
    return model, tokenizer, active_profile


def unload_model(model: Any) -> None:
    """Aggressively free VRAM before loading another model (E2 one-model rule)."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def batched_generate(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    desc: str = "Generating",
) -> Tuple[List[str], List[int]]:
    """Greedy left-padded batched KV-cached generation. Returns (texts, gen_token_counts)."""
    tokenizer.padding_side = "left"
    outputs_text: List[str] = []
    gen_lengths: List[int] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    for start in tqdm(range(0, len(prompts), batch_size), desc=desc, leave=False):
        batch = list(prompts[start : start + batch_size])
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        new_tokens = gen_ids[:, prompt_len:]
        for row in new_tokens:
            # Count generated tokens up to first eos/pad
            tok_list = row.tolist()
            valid_len = 0
            for tid in tok_list:
                if tid == pad_id or tid == eos_id:
                    break
                valid_len += 1
            gen_lengths.append(valid_len)
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs_text.extend([t.strip() for t in decoded])
    return outputs_text, gen_lengths


def truncate_to_budget(texts: Sequence[str], tokenizer: Any, budget: int) -> Tuple[List[str], List[int]]:
    """Truncate each text to at most `budget` tokens under `tokenizer`."""
    truncated: List[str] = []
    tok_counts: List[int] = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)[:budget]
        tok_counts.append(len(ids))
        truncated.append(tokenizer.decode(ids, skip_special_tokens=True))
    return truncated, tok_counts


# ---------------------------------------------------------------------------
# Data Loading & Hidden-State Size Estimator
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_task_test_splits(data_dir: Path, smoke: bool = False) -> Dict[str, List[Dict[str, Any]]]:
    """Load T1 (N=4,8,16) and T2 test splits."""
    t1_dir = data_dir / ("t1_smoke" if smoke else "t1")
    t2_dir = data_dir / ("t2_smoke" if smoke else "t2")
    splits: Dict[str, List[Dict[str, Any]]] = {}
    for n in (4, 8, 16):
        p = t1_dir / f"t1_test_N{n}.jsonl"
        if p.exists():
            splits[f"t1_N{n}"] = read_jsonl(p)
    p2 = t2_dir / "t2_test.jsonl"
    if p2.exists():
        splits["t2"] = read_jsonl(p2)
    return splits


def estimate_hidden_state_cache_gb(
    data_dir: Path,
    models: Sequence[str] = ("Qwen/Qwen3-1.7B", "meta-llama/Llama-3.2-1B-Instruct"),
    smoke: bool = False,
) -> Dict[str, Any]:
    """Estimate exact FP16 cached sender hidden-state RAM/disk footprint (GB)."""
    paths = get_paths()
    t1_dir = data_dir / ("t1_smoke" if smoke else "t1")
    t2_dir = data_dir / ("t2_smoke" if smoke else "t2")

    split_files = {
        "t1_train": t1_dir / "t1_train.jsonl",
        "t1_val": t1_dir / "t1_val.jsonl",
        "t1_test_N4": t1_dir / "t1_test_N4.jsonl",
        "t1_test_N8": t1_dir / "t1_test_N8.jsonl",
        "t1_test_N16": t1_dir / "t1_test_N16.jsonl",
        "t2_train": t2_dir / "t2_train.jsonl",
        "t2_val": t2_dir / "t2_val.jsonl",
        "t2_test": t2_dir / "t2_test.jsonl",
    }
    loaded_splits = {k: read_jsonl(p) for k, p in split_files.items() if p.exists()}

    report: Dict[str, Any] = {}
    for m in models:
        cfg = AutoConfig.from_pretrained(m, cache_dir=str(paths["hf_cache"]))
        tok = AutoTokenizer.from_pretrained(m, cache_dir=str(paths["hf_cache"]))
        d = int(cfg.hidden_size)
        per_split: Dict[str, Any] = {}
        total_gb = 0.0
        for split_name, rows in loaded_splits.items():
            # Sample up to 1000 rows to estimate mean token length accurately & quickly
            sample = rows[:1000]
            lens = [len(tok.encode(r["sender_context"], add_special_tokens=True)) for r in sample]
            mean_len = float(np.mean(lens)) if lens else 0.0
            max_len = int(np.max(lens)) if lens else 0
            # FP16 = 2 bytes per element: N_rows * mean_len * hidden_size * 2
            bytes_est = len(rows) * mean_len * d * 2
            gb_est = bytes_est / (1024 ** 3)
            total_gb += gb_est
            per_split[split_name] = {
                "n_rows": len(rows),
                "mean_tokens": round(mean_len, 1),
                "max_tokens": max_len,
                "fp16_gb": round(gb_est, 3),
            }
        report[m] = {
            "hidden_size": d,
            "total_fp16_gb": round(total_gb, 3),
            "splits": per_split,
        }
    return report


# ---------------------------------------------------------------------------
# Message Cache Helpers (Enables Resume & Cross-Family E2 Reuse)
# ---------------------------------------------------------------------------

def _safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def get_message_cache_path(
    cache_dir: Path,
    sender_model: str,
    task_key: str,
    condition: str,
    budget: Optional[int],
    n_items: int,
) -> Path:
    b_tag = f"B{budget}" if budget is not None else "full"
    fname = f"{_safe_name(sender_model)}__{task_key}__{condition}__{b_tag}__n{n_items}.jsonl"
    return cache_dir / fname


def load_cached_messages(path: Path) -> Optional[Tuple[List[str], List[int]]]:
    if not path.exists():
        return None
    rows = read_jsonl(path)
    return [r["message"] for r in rows], [int(r["sender_tokens"]) for r in rows]


def save_cached_messages(
    path: Path,
    item_ids: Sequence[str],
    messages: Sequence[str],
    sender_tokens: Sequence[int],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item_id, msg, tok in zip(item_ids, messages, sender_tokens):
            f.write(
                json.dumps(
                    {"id": item_id, "message": msg, "sender_tokens": int(tok)},
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_completed_keys(results_jsonl: Path) -> set:
    """Return set of (pair, task_key, condition, budget) already logged."""
    if not results_jsonl.exists():
        return set()
    done = set()
    for row in read_jsonl(results_jsonl):
        done.add((row.get("pair"), row.get("task_key"), row.get("condition"), row.get("budget")))
    return done


# ---------------------------------------------------------------------------
# Main Stage 0 Evaluation Pipeline
# ---------------------------------------------------------------------------

def get_conditions_for_task(task_key: str, budgets: Sequence[int]) -> List[Tuple[str, Optional[int], bool]]:
    """Return list of (condition, budget, is_headline)."""
    conds: List[Tuple[str, Optional[int], bool]] = [
        ("C0", None, True),
        ("C1", None, True),
    ]
    for b in budgets:
        conds.append(("C2a", b, False))
    for b in budgets:
        conds.append(("C2b", b, False))
    for b in budgets:
        conds.append(("C2c", b, True))
    if task_key.startswith("t1"):
        for b in budgets:
            conds.append(("C2d", b, True))
    return conds


def prepare_sender_messages_for_pair(
    sender_model_name: str,
    task_splits: Dict[str, List[Dict[str, Any]]],
    budgets: Sequence[int],
    profile: HardwareProfile,
    cache_dir: Path,
    off_frontier_500: bool,
    force_fp32: bool = False,
    existing_model: Any = None,
    existing_tokenizer: Any = None,
) -> Tuple[int, Optional[Any], Optional[Any], HardwareProfile]:
    """Generate & cache all C2a/C2b/C2c/C2d sender messages using ONLY the sender model.

    Returns (sender_vocab_size, model_if_loaded, tokenizer_if_loaded, active_profile).
    """
    paths = get_paths()
    tok = existing_tokenizer or AutoTokenizer.from_pretrained(
        sender_model_name, cache_dir=str(paths["hf_cache"])
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sender_vocab_size = len(tok)

    # Check if any generative condition (C2a, C2c) actually needs GPU inference
    needed_gen: List[Tuple[str, str, int, List[Dict[str, Any]], Path]] = []
    for task_key, rows in task_splits.items():
        task_type = "t1" if task_key.startswith("t1") else "t2"
        for cond, budget, is_headline in get_conditions_for_task(task_key, budgets):
            eval_rows = rows[:500] if (off_frontier_500 and not is_headline) else rows
            if cond in ("C0", "C1"):
                continue
            cache_path = get_message_cache_path(
                cache_dir, sender_model_name, task_key, cond, budget, len(eval_rows)
            )
            if cache_path.exists():
                continue
            if cond == "C2b":
                msgs, toks = truncate_to_budget([r["sender_context"] for r in eval_rows], tok, int(budget))
                save_cached_messages(cache_path, [r["id"] for r in eval_rows], msgs, toks)
            elif cond == "C2d":
                msgs, toks = truncate_to_budget([r["minimal_schema"] for r in eval_rows], tok, int(budget))
                save_cached_messages(cache_path, [r["id"] for r in eval_rows], msgs, toks)
            elif cond in ("C2a", "C2c"):
                needed_gen.append((task_key, cond, int(budget), eval_rows, cache_path))

    model = existing_model
    active_profile = profile
    if needed_gen:
        if model is None:
            print(f"[Sender] Loading {sender_model_name} to generate {len(needed_gen)} cached message sets...")
            model, tok, active_profile = load_frozen_llm(sender_model_name, profile, force_fp32=force_fp32)
        for task_key, cond, budget, eval_rows, cache_path in needed_gen:
            task_type = "t1" if task_key.startswith("t1") else "t2"
            prompts = [
                format_chat_prompt(
                    tok,
                    build_sender_prompt(task_type, cond, r["sender_context"], budget),
                    sender_model_name,
                )
                for r in eval_rows
            ]
            msgs, _ = batched_generate(
                model,
                tok,
                prompts,
                max_new_tokens=budget,
                batch_size=active_profile.eval_batch_size,
                desc=f"Sender {cond} B={budget} {task_key}",
            )
            # Enforce strict token cap under sender tokenizer
            msgs_trunc, tok_counts = truncate_to_budget(msgs, tok, budget)
            save_cached_messages(cache_path, [r["id"] for r in eval_rows], msgs_trunc, tok_counts)

    return sender_vocab_size, model, tok, active_profile


def run_pair_stage0(
    pair_key: str,
    task_splits: Dict[str, List[Dict[str, Any]]],
    budgets: Sequence[int],
    profile: HardwareProfile,
    results_jsonl: Path,
    cache_dir: Path,
    off_frontier_500: bool = True,
    force_fp32_sender: bool = False,
    force_fp32_receiver: bool = False,
    seed: int = 42,
    force_rerun: bool = False,
) -> List[Dict[str, Any]]:
    """Run all Stage 0 text conditions for a single (sender -> receiver) pair."""
    sender_name, receiver_name = PAIR_REGISTRY[pair_key]
    is_homogeneous = sender_name == receiver_name
    completed = set() if force_rerun else load_completed_keys(results_jsonl)

    print("\n" + "=" * 72)
    print(f"STAGE 0 PAIR: {pair_key} ({sender_name} -> {receiver_name})")
    print("=" * 72)

    # Phase 1: Sender messages (uses ONLY sender model; reuses cache if present)
    sender_vocab_size, sender_model, sender_tok, sender_profile = prepare_sender_messages_for_pair(
        sender_model_name=sender_name,
        task_splits=task_splits,
        budgets=budgets,
        profile=profile,
        cache_dir=cache_dir,
        off_frontier_500=off_frontier_500,
        force_fp32=force_fp32_sender,
    )

    # Enforce ONE MODEL OBJECT PER RUN: unload sender before loading different receiver
    if not is_homogeneous and sender_model is not None:
        print(f"[E2 One-Model Rule] Unloading sender {sender_name} before loading receiver {receiver_name}...")
        unload_model(sender_model)
        sender_model = None

    # Phase 2: Receiver evaluation + entropy bit scoring
    if is_homogeneous and sender_model is not None:
        recv_model, recv_tok, recv_profile = sender_model, sender_tok, sender_profile
    else:
        recv_model, recv_tok, recv_profile = load_frozen_llm(
            receiver_name, profile, force_fp32=force_fp32_receiver
        )

    entropy_scorer = TextEntropyScorer(
        model=recv_model,
        tokenizer=recv_tok,
        batch_size=recv_profile.eval_batch_size,
    )

    t2_max_new_tokens = 256
    new_records: List[Dict[str, Any]] = []

    for task_key, rows in task_splits.items():
        task_type = "t1" if task_key.startswith("t1") else "t2"
        conditions = get_conditions_for_task(task_key, budgets)

        for cond, budget, is_headline in conditions:
            if (pair_key, task_key, cond, budget) in completed:
                print(f"[Skip] Already completed: {pair_key} | {task_key} | {cond} | B={budget}")
                continue

            eval_rows = rows[:500] if (off_frontier_500 and not is_headline) else rows
            t0 = time.time()

            # Resolve messages and sender token counts
            if cond == "C0":
                messages: List[Optional[str]] = [None] * len(eval_rows)
                sender_toks = [0] * len(eval_rows)
            elif cond == "C1":
                messages = [r["sender_context"] for r in eval_rows]
                sender_toks = [
                    len(sender_tok.encode(m, add_special_tokens=False)) for m in messages  # type: ignore[arg-type]
                ]
            else:
                cache_path = get_message_cache_path(
                    cache_dir, sender_name, task_key, cond, budget, len(eval_rows)
                )
                cached = load_cached_messages(cache_path)
                assert cached is not None, f"Missing cached messages at {cache_path}"
                messages_str, sender_toks = cached
                messages = list(messages_str)

            # Build receiver prompts
            recv_prompts = [
                format_chat_prompt(
                    recv_tok,
                    build_receiver_prompt(task_type, msg, r["receiver_question"]),
                    receiver_name,
                )
                for msg, r in zip(messages, eval_rows)
            ]

            max_new = 32 if task_type == "t1" else t2_max_new_tokens
            preds, gen_lens = batched_generate(
                recv_model,
                recv_tok,
                recv_prompts,
                max_new_tokens=max_new,
                batch_size=recv_profile.eval_batch_size,
                desc=f"Recv {pair_key} {task_key} {cond} B={budget}",
            )

            # T2 Oracle Truncation Check (Stage 0 mandatory rule)
            truncation_triggered = False
            if task_type == "t2" and cond == "C1" and max_new == 256:
                prelim = [
                    score_t2_item(p, r["answer"], r["sender_numbers"], gl, max_new)
                    for p, r, gl in zip(preds, eval_rows, gen_lens)
                ]
                trunc_rate = float(np.mean([x["truncated_without_answer"] for x in prelim]))
                if trunc_rate > 0.02:
                    print(
                        f"[T2 Truncation Check] C1 truncation rate = {100*trunc_rate:.2f}% (>2%). "
                        f"Raising max_new_tokens 256 -> 384 for all T2 conditions!"
                    )
                    t2_max_new_tokens = 384
                    max_new = 384
                    truncation_triggered = True
                    preds, gen_lens = batched_generate(
                        recv_model,
                        recv_tok,
                        recv_prompts,
                        max_new_tokens=max_new,
                        batch_size=recv_profile.eval_batch_size,
                        desc=f"Recv {pair_key} {task_key} C1 (384)",
                    )

            # Score task metrics
            if task_type == "t1":
                em_vals = [float(score_t1_em(p, r["answer"])) for p, r in zip(preds, eval_rows)]
                em_mean = float(np.mean(em_vals))
                em_ci = bootstrap_ci95(em_vals, seed=seed)
                num_recall_mean = None
                exact_fid_mean = None
                trunc_rate_final = None
            else:
                scored = [
                    score_t2_item(p, r["answer"], r["sender_numbers"], gl, max_new)
                    for p, r, gl in zip(preds, eval_rows, gen_lens)
                ]
                em_vals = [x["em"] for x in scored]
                em_mean = float(np.mean(em_vals))
                em_ci = bootstrap_ci95(em_vals, seed=seed)
                num_recall_mean = round(float(np.mean([x["number_recall"] for x in scored])), 4)
                exact_fid_mean = round(float(np.mean([x["exact_number_fidelity"] for x in scored])), 4)
                trunc_rate_final = round(float(np.mean([x["truncated_without_answer"] for x in scored])), 4)

            # Dual Bit Accounting
            sender_toks_mean = float(np.mean(sender_toks))
            nom_bits_mean = nominal_text_bits(sender_toks_mean, sender_vocab_size)
            if cond == "C0":
                ent_stats = {
                    "entropy_bits_mean": 0.0,
                    "entropy_bits_std": 0.0,
                    "receiver_tokens_mean": 0.0,
                }
            else:
                ent_stats = entropy_scorer.score_messages([m or "" for m in messages])

            wall_sec = round(time.time() - t0, 2)
            cfg_dict = {
                "pair": pair_key,
                "sender": sender_name,
                "receiver": receiver_name,
                "task_key": task_key,
                "condition": cond,
                "budget": budget,
                "max_new_tokens": max_new,
                "n_examples": len(eval_rows),
                "seed": seed,
            }
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": "stage0",
                "pair": pair_key,
                "sender": sender_name,
                "receiver": receiver_name,
                "task_key": task_key,
                "condition": cond,
                "budget": budget,
                "is_headline": is_headline,
                "n_examples": len(eval_rows),
                "em": round(em_mean, 4),
                "em_ci95": list(em_ci),
                "number_recall": num_recall_mean,
                "exact_number_fidelity": exact_fid_mean,
                "truncation_rate": trunc_rate_final,
                "truncation_triggered_384": truncation_triggered,
                "max_new_tokens": max_new,
                "sender_vocab_size": sender_vocab_size,
                "sender_tokens_mean": round(sender_toks_mean, 2),
                "receiver_tokens_mean": round(float(ent_stats["receiver_tokens_mean"]), 2),
                "nominal_bits_mean": round(nom_bits_mean, 2),
                "entropy_bits_mean": round(float(ent_stats["entropy_bits_mean"]), 2),
                "gpu_name": recv_profile.gpu_name,
                "gpu_tier": recv_profile.gpu_tier,
                "model_dtype": recv_profile.model_dtype_str,
                "fp32_fallback": recv_profile.fp32_fallback,
                "wall_time_sec": wall_sec,
                "config_hash": compute_config_hash(cfg_dict),
                "seed": seed,
            }
            append_jsonl(results_jsonl, record)
            new_records.append(record)
            print(
                f"[Result] {pair_key} | {task_key:7s} | {cond:3s} B={str(budget):>4s} | "
                f"EM={100*em_mean:5.1f}% | nom={nom_bits_mean:6.1f}b | ent={ent_stats['entropy_bits_mean']:6.1f}b | "
                f"num_rec={num_recall_mean} | {wall_sec:.1f}s"
            )

    unload_model(recv_model)
    return new_records


def format_stage0_summary_markdown(results_jsonl: Path) -> str:
    """Render a compact Markdown summary table from stage0_results.jsonl for paste-back."""
    if not results_jsonl.exists():
        return "No results found."
    rows = read_jsonl(results_jsonl)
    lines = [
        "| Pair | Task | Cond | B | N | EM (%) | 95% CI | NumRec | Trunc% | Nom Bits | Ent Bits | Dtype | GPU |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        nr = f"{100*r['number_recall']:.1f}" if r.get("number_recall") is not None else "-"
        tr = f"{100*r['truncation_rate']:.1f}" if r.get("truncation_rate") is not None else "-"
        ci = f"[{100*r['em_ci95'][0]:.1f}, {100*r['em_ci95'][1]:.1f}]"
        lines.append(
            f"| {r['pair']} | {r['task_key']} | {r['condition']} | {r['budget'] or '-'} | "
            f"{r['n_examples']} | {100*r['em']:.1f} | {ci} | {nr} | {tr} | "
            f"{r['nominal_bits_mean']:.1f} | {r['entropy_bits_mean']:.1f} | "
            f"{r['model_dtype']} | {r['gpu_tier']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0 text baselines (C0-C2d).")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=["qwen3_1.7b", "llama3.2_1b", "e2_qwen_to_llama"],
        choices=list(PAIR_REGISTRY.keys()),
    )
    parser.add_argument("--tasks", nargs="+", default=["t1_N4", "t1_N8", "t1_N16", "t2"])
    parser.add_argument("--smoke", action="store_true", help="Fast <5 min smoke test on Qwen3-0.6B.")
    parser.add_argument("--full-all", action="store_true", help="Evaluate off-frontier points on full test set instead of 500-item subset.")
    parser.add_argument("--force-fp32-qwen", action="store_true", help="Apply strict T4-only FP32 fallback for Qwen3-1.7B.")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    profile = detect_hardware()
    paths = get_paths()

    if args.smoke:
        pairs = ["smoke"]
        budgets = SMOKE_BUDGETS
        results_jsonl = paths["results_dir"] / "stage0_smoke_results.jsonl"
        cache_dir = paths["messages_cache_dir"] / "smoke"
    else:
        pairs = args.pairs
        budgets = DEFAULT_BUDGETS
        results_jsonl = paths["results_dir"] / "stage0_results.jsonl"
        cache_dir = paths["messages_cache_dir"] / "stage0"

    all_splits = load_task_test_splits(paths["data_dir"], smoke=args.smoke)
    task_splits = {k: v for k, v in all_splits.items() if k in args.tasks}
    assert task_splits, f"No datasets found in {paths['data_dir']}. Run build_t1_registry.py and build_t2_gsm8k_split.py first."

    for pair_key in pairs:
        sender_name, receiver_name = PAIR_REGISTRY[pair_key]
        fp32_s = args.force_fp32_qwen and ("qwen3-1.7b" in sender_name.lower())
        fp32_r = args.force_fp32_qwen and ("qwen3-1.7b" in receiver_name.lower())
        run_pair_stage0(
            pair_key=pair_key,
            task_splits=task_splits,
            budgets=budgets,
            profile=profile,
            results_jsonl=results_jsonl,
            cache_dir=cache_dir,
            off_frontier_500=not args.full_all,
            force_fp32_sender=fp32_s,
            force_fp32_receiver=fp32_r,
            seed=args.seed,
            force_rerun=args.force_rerun,
        )

    print("\n=== STAGE 0 MARKDOWN SUMMARY ===")
    print(format_stage0_summary_markdown(results_jsonl))


if __name__ == "__main__":
    main()
