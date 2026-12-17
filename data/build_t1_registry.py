"""Build T1: Synthetic Fixed-Roster Registry (Exact-Information Task).

Design (Research Plan v4):
- Fixed nested rosters: R_4 subset R_8 subset R_16.
- Entities appear in random order in sender_context; receiver knows the roster
  and queries by entity name -> neither entity identity nor order carries information.
- Uniform independent attributes per entity:
    * colors: 16 (4 bits)
    * cities: 64 (6 bits)
    * codes:  1024 four-digit codes 1000..2023 (10 bits, no leading-zero ambiguity)
  -> 20 bits/entity exactly:
    * H_task(4)  = 80 bits
    * H_task(8)  = 160 bits (inside [128, 256] bits)
    * H_task(16) = 320 bits
  -> Per-question answer entropy:
    * color: 4.0 bits, city: 6.0 bits, code: 10.0 bits
    * expected E[H(A|Q)] = 20/3 = 6.6667 bits.
- Default sizing:
    * Train mixture: 15,000 examples (5,000 per N in {4, 8, 16})
    * Val mixture:    1,500 examples (500 per N)
    * Test:           2,000 examples per N (6,000 total)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

ROSTER_16: List[str] = [
    "Alice", "Bob", "Carol", "David",
    "Elena", "Frank", "Grace", "Henry",
    "Iris", "Jack", "Karen", "Liam",
    "Maya", "Noah", "Olga", "Paul",
]

ROSTERS: Dict[int, List[str]] = {
    4: ROSTER_16[:4],
    8: ROSTER_16[:8],
    16: ROSTER_16[:16],
}

COLORS_16: List[str] = [
    "red", "blue", "green", "yellow",
    "orange", "purple", "pink", "brown",
    "black", "white", "gray", "cyan",
    "teal", "navy", "gold", "silver",
]

CITIES_64: List[str] = [
    "Tokyo", "Paris", "London", "Berlin", "Madrid", "Rome", "Vienna", "Prague",
    "Athens", "Lisbon", "Dublin", "Oslo", "Zurich", "Warsaw", "Boston", "Austin",
    "Denver", "Seattle", "Miami", "Chicago", "Dallas", "Atlanta", "Detroit", "Phoenix",
    "Toronto", "Ottawa", "Montreal", "Sydney", "Perth", "Cairo", "Lagos", "Nairobi",
    "Accra", "Rabat", "Tunis", "Seoul", "Osaka", "Kyoto", "Taipei", "Manila",
    "Hanoi", "Bangkok", "Mumbai", "Delhi", "Lahore", "Karachi", "Dhaka", "Riyadh",
    "Doha", "Muscat", "Amman", "Beirut", "Ankara", "Baku", "Tbilisi", "Lima",
    "Bogota", "Quito", "Cusco", "Havana", "Panama", "Bremen", "Lyon", "Milan",
]

CODES_1024: List[str] = [str(i) for i in range(1000, 2024)]
ATTRIBUTES: List[str] = ["color", "city", "code"]


def validate_vocabularies() -> Dict[str, Any]:
    """Assert exact power-of-2 vocabulary sizes and uniqueness."""
    assert len(set(ROSTER_16)) == 16
    assert len(set(COLORS_16)) == 16
    assert len(set(CITIES_64)) == 64
    assert len(set(CODES_1024)) == 1024
    assert set(ROSTERS[4]).issubset(ROSTERS[8])
    assert set(ROSTERS[8]).issubset(ROSTERS[16])

    h_color = math.log2(len(COLORS_16))
    h_city = math.log2(len(CITIES_64))
    h_code = math.log2(len(CODES_1024))
    h_per_entity = h_color + h_city + h_code
    h_task = {str(n): round(n * h_per_entity, 6) for n in (4, 8, 16)}
    return {
        "rosters": {str(k): v for k, v in ROSTERS.items()},
        "vocab_sizes": {
            "colors": len(COLORS_16),
            "cities": len(CITIES_64),
            "codes": len(CODES_1024),
        },
        "bits_per_attribute": {
            "color": h_color,
            "city": h_city,
            "code": h_code,
        },
        "bits_per_entity": h_per_entity,
        "H_task_bits": h_task,
        "expected_answer_entropy_bits": round((h_color + h_city + h_code) / 3.0, 6),
    }


def format_minimal_schema(records: Dict[str, Dict[str, str]], n: int) -> str:
    """Programmatic minimal schema (C2d) in canonical roster order."""
    roster = ROSTERS[n]
    parts = [
        f"{name}:{records[name]['color']},{records[name]['city']},{records[name]['code']}"
        for name in roster
    ]
    return "; ".join(parts)


def sample_example(rng: random.Random, n: int, split: str, idx: int) -> Dict[str, Any]:
    """Generate one T1 example with exact uniform independent attributes."""
    roster = ROSTERS[n]
    records: Dict[str, Dict[str, str]] = {}
    for name in roster:
        records[name] = {
            "color": rng.choice(COLORS_16),
            "city": rng.choice(CITIES_64),
            "code": rng.choice(CODES_1024),
        }

    order = list(roster)
    rng.shuffle(order)
    lines = [
        f"Entity: {name}; color: {records[name]['color']}; city: {records[name]['city']}; code: {records[name]['code']}"
        for name in order
    ]
    sender_context = "\n".join(lines)

    query_entity = rng.choice(roster)
    query_attr = rng.choice(ATTRIBUTES)
    receiver_question = f"What is {query_entity}'s {query_attr}?"
    answer = records[query_entity][query_attr]

    return {
        "id": f"t1_{split}_N{n}_{idx:05d}",
        "task": "t1",
        "N": n,
        "split": split,
        "sender_context": sender_context,
        "receiver_question": receiver_question,
        "query_entity": query_entity,
        "query_attr": query_attr,
        "answer": answer,
        "records": records,
        "minimal_schema": format_minimal_schema(records, n),
        "subset_500": idx < 500,
    }


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_t1(
    out_dir: Path,
    train_per_n: int = 5000,
    val_per_n: int = 500,
    test_per_n: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build and persist T1 train mixture, val mixture, and per-N test splits."""
    meta = validate_vocabularies()
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}

    for n in (4, 8, 16):
        for i in range(train_per_n):
            train_rows.append(sample_example(rng, n, "train", i))
        for i in range(val_per_n):
            val_rows.append(sample_example(rng, n, "val", i))
        test_rows = [sample_example(rng, n, "test", i) for i in range(test_per_n)]
        write_jsonl(out_dir / f"t1_test_N{n}.jsonl", test_rows)
        counts[f"test_N{n}"] = len(test_rows)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    write_jsonl(out_dir / "t1_train.jsonl", train_rows)
    write_jsonl(out_dir / "t1_val.jsonl", val_rows)
    counts["train_total"] = len(train_rows)
    counts["train_per_N"] = train_per_n
    counts["val_total"] = len(val_rows)
    counts["val_per_N"] = val_per_n

    meta["seed"] = seed
    meta["counts"] = counts
    meta["vocabs"] = {
        "colors": COLORS_16,
        "cities": CITIES_64,
        "codes_range": [CODES_1024[0], CODES_1024[-1]],
    }
    with open(out_dir / "t1_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[T1] Saved dataset to {out_dir}")
    print(f"[T1] Counts: {counts}")
    print(f"[T1] Exact H_task (bits): {meta['H_task_bits']} | E[H(A|Q)] = {meta['expected_answer_entropy_bits']} bits")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build T1 Fixed-Roster Registry dataset.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory (defaults to Drive/outputs data/t1).")
    parser.add_argument("--train-per-n", type=int, default=5000)
    parser.add_argument("--val-per-n", type=int, default=500)
    parser.add_argument("--test-per-n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Build tiny 50-example splits for smoke testing.")
    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        from utils.hardware import get_paths
        out_dir = get_paths()["data_dir"] / "t1"

    if args.smoke:
        out_dir = out_dir.parent / "t1_smoke"
        build_t1(out_dir, train_per_n=50, val_per_n=20, test_per_n=50, seed=args.seed)
    else:
        build_t1(
            out_dir,
            train_per_n=args.train_per_n,
            val_per_n=args.val_per_n,
            test_per_n=args.test_per_n,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
