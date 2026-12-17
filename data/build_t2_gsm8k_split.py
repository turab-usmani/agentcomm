"""Build T2: Split GSM8K (Sender-Only Reasoning + Number-Recall Diagnostic).

Design (Research Plan v4):
- Source: openai/gsm8k ("main" config).
- Split:
    * sender_context: all sentences except the final question sentence.
    * receiver_question: only the final question sentence.
- Mandatory filter:
    * Drop any example with < 2 sentences (empty sender_context).
    * Drop any example whose final question sentence contains digits (0-9).
- Extract ground-truth final numeric answer (after "####") and all numbers
  appearing in sender_context (for the T2 Number Recall diagnostic).
- Report exact raw and filtered train/val/test counts in t2_meta.json.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Common abbreviations that should not trigger sentence splits
_ABBREV_PATTERN = re.compile(
    r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|Inc|Ltd|U\.S|a\.m|p\.m)\.",
    flags=re.IGNORECASE,
)

# Number regex: matches integers, comma-formatted ints, and decimals (with optional leading minus)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\$)?(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)(?![A-Za-z0-9_])")


def normalize_number(raw: str) -> str:
    """Canonicalize a numeric string (strip $, commas, trailing .0)."""
    s = raw.strip().replace("$", "").replace(",", "")
    if not s:
        return s
    try:
        val = float(s)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return s


def extract_numbers(text: str) -> List[str]:
    """Extract all numbers from text in canonical form (preserving order, deduplicated)."""
    found = [normalize_number(m.group(1)) for m in _NUMBER_RE.finditer(text)]
    seen = set()
    unique = []
    for num in found:
        if num and num not in seen:
            seen.add(num)
            unique.append(num)
    return unique


def extract_gsm8k_answer(answer_text: str) -> Optional[str]:
    """Extract canonical final numeric answer after '####'."""
    match = re.search(r"####\s*([^\n]+)", answer_text)
    if not match:
        return None
    return normalize_number(match.group(1))


def split_sentences(text: str) -> List[str]:
    """Split GSM8K problem text into sentences without breaking on decimals or abbreviations."""
    cleaned = " ".join(text.strip().split())
    # Protect abbreviations with a placeholder token
    protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), cleaned)
    # Split on sentence-ending punctuation followed by whitespace (not inside decimals like 3.5)
    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return sentences


def process_gsm8k_split(
    dataset_split: Any,
    split_name: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter and split a GSM8K split into sender_context and receiver_question."""
    rows: List[Dict[str, Any]] = []
    stats = {
        "raw_total": len(dataset_split),
        "dropped_lt_2_sentences": 0,
        "dropped_digit_in_question": 0,
        "dropped_no_answer": 0,
        "kept": 0,
    }

    for raw_idx, item in enumerate(dataset_split):
        sentences = split_sentences(item["question"])
        if len(sentences) < 2:
            stats["dropped_lt_2_sentences"] += 1
            continue

        receiver_question = sentences[-1]
        sender_context = " ".join(sentences[:-1]).strip()

        if re.search(r"\d", receiver_question):
            stats["dropped_digit_in_question"] += 1
            continue

        answer = extract_gsm8k_answer(item["answer"])
        if answer is None:
            stats["dropped_no_answer"] += 1
            continue

        sender_numbers = extract_numbers(sender_context)
        idx = len(rows)
        rows.append(
            {
                "id": f"t2_{split_name}_{idx:05d}",
                "raw_idx": raw_idx,
                "task": "t2",
                "split": split_name,
                "sender_context": sender_context,
                "receiver_question": receiver_question,
                "answer": answer,
                "full_solution": item["answer"],
                "sender_numbers": sender_numbers,
                "subset_500": idx < 500,
            }
        )

    stats["kept"] = len(rows)
    return rows, stats


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_t2(
    out_dir: Path,
    val_size: int = 500,
    seed: int = 42,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Download openai/gsm8k, apply split + digit filter, and save JSONL files."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("openai/gsm8k", "main")

    train_all, train_stats = process_gsm8k_split(ds["train"], "train")
    test_rows, test_stats = process_gsm8k_split(ds["test"], "test")

    rng = random.Random(seed)
    rng.shuffle(train_all)

    if smoke:
        val_rows = train_all[:20]
        train_rows = train_all[20:70]
        test_rows = test_rows[:50]
    else:
        actual_val = min(val_size, max(1, len(train_all) // 10))
        val_rows = train_all[:actual_val]
        train_rows = train_all[actual_val:]

    # Re-index split tags cleanly
    for i, r in enumerate(val_rows):
        r["split"] = "val"
        r["id"] = f"t2_val_{i:05d}"
    for i, r in enumerate(train_rows):
        r["split"] = "train"
        r["id"] = f"t2_train_{i:05d}"
    for i, r in enumerate(test_rows):
        r["subset_500"] = i < 500

    write_jsonl(out_dir / "t2_train.jsonl", train_rows)
    write_jsonl(out_dir / "t2_val.jsonl", val_rows)
    write_jsonl(out_dir / "t2_test.jsonl", test_rows)

    meta = {
        "dataset": "openai/gsm8k",
        "config": "main",
        "seed": seed,
        "smoke": smoke,
        "filter_rule": "len(sentences) >= 2 AND no digits (0-9) in final question sentence",
        "raw_and_filtered_stats": {
            "train_split_before_val_carve": train_stats,
            "test_split": test_stats,
        },
        "final_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
            "train_plus_val": len(train_rows) + len(val_rows),
        },
    }
    with open(out_dir / "t2_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[T2] Saved Split GSM8K dataset to {out_dir}")
    print(f"[T2] Filtered counts: {meta['final_counts']}")
    print(f"[T2] Train filter stats: {train_stats}")
    print(f"[T2] Test filter stats:  {test_stats}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T2 Split GSM8K dataset.")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--val-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        from utils.hardware import get_paths
        out_dir = get_paths()["data_dir"] / "t2"

    if args.smoke:
        out_dir = out_dir.parent / "t2_smoke"
    build_t2(out_dir, val_size=args.val_size, seed=args.seed, smoke=args.smoke)


if __name__ == "__main__":
    main()
