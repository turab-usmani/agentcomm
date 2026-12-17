"""Dual bit accounting: Nominal bits and Entropy bits (Research Plan v4, Section 3.5).

1. Nominal bits:
   - Text: token_count * log2(|V|), using the sender's tokenizer vocabulary size.
     For E2 heterogeneous text, receiver_token_count is also logged alongside.
   - FSQ:  M * sum(log2(L_i)).
   - RVQ:  M * depth * log2(codebook_size).
   - PTQ:  configured code length (M * subvectors * bits_per_unit).

2. Entropy bits:
   - Text: Receiver frozen model cross-entropy on the message,
       -sum_t log2 P(x_t | x_<t), with a neutral prefix ("Message:\n").
     Never uses gzip.
   - Codes (C5a-b, C4a-c): Test-set cross-entropy under a train-fitted,
     Jeffreys-smoothed (+0.5) prior factorized into small-alphabet atomic units.
     Never uses plug-in test-set entropy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


NEUTRAL_ENTROPY_PREFIX = "Message:\n"


# ---------------------------------------------------------------------------
# 1. Nominal Bit Accounting
# ---------------------------------------------------------------------------

def nominal_text_bits(token_count: float, vocab_size: int) -> float:
    """Exact nominal bits for a text message of `token_count` tokens."""
    if token_count <= 0:
        return 0.0
    return float(token_count) * math.log2(vocab_size)


def nominal_code_bits_fsq(num_slots: int, levels: Sequence[int]) -> float:
    """Exact nominal bits for FSQ with `num_slots` slots and per-dim `levels`."""
    bits_per_slot = sum(math.log2(int(lv)) for lv in levels)
    return float(num_slots) * bits_per_slot


def nominal_code_bits_rvq(num_slots: int, codebook_size: int, depth: int) -> float:
    """Exact nominal bits for RVQ/ResidualFSQ with `depth` active stages."""
    return float(num_slots * depth) * math.log2(codebook_size)


def nominal_code_bits_ptq(num_slots: int, subvectors: int, bits_per_unit: float) -> float:
    """Exact nominal bits for PTQ (PCA scalar, k-means, or PQ)."""
    return float(num_slots * subvectors) * float(bits_per_unit)


# ---------------------------------------------------------------------------
# 2. Frozen-Model Text Entropy Accounting
# ---------------------------------------------------------------------------

class TextEntropyScorer:
    """Scores message cross-entropy in bits using a frozen receiver LLM.

    Computes -sum_t log2 P(x_t | prefix, x_<t) strictly over the message tokens,
    masking out the neutral prefix and any padding tokens.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        batch_size: int = 32,
        neutral_prefix: str = NEUTRAL_ENTROPY_PREFIX,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.neutral_prefix = neutral_prefix
        self.prefix_ids: List[int] = tokenizer.encode(neutral_prefix, add_special_tokens=True)
        self.pad_id: int = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )

    @torch.no_grad()
    def score_messages(self, messages: Sequence[str]) -> Dict[str, Any]:
        """Return per-message and aggregate entropy bits and receiver token counts."""
        if not messages:
            return {
                "entropy_bits_mean": 0.0,
                "entropy_bits_std": 0.0,
                "receiver_tokens_mean": 0.0,
                "per_item_bits": [],
                "per_item_tokens": [],
            }

        device = next(self.model.parameters()).device
        per_item_bits: List[float] = []
        per_item_tokens: List[int] = []
        ln2 = math.log(2.0)

        # Tokenize message bodies without adding extra BOS/special tokens
        msg_token_lists: List[List[int]] = [
            self.tokenizer.encode(m, add_special_tokens=False) if m else []
            for m in messages
        ]

        # Track empty messages cleanly (0 bits, 0 tokens)
        non_empty_indices = [i for i, toks in enumerate(msg_token_lists) if len(toks) > 0]
        bits_map: Dict[int, float] = {i: 0.0 for i in range(len(messages))}
        toks_map: Dict[int, int] = {i: len(toks) for i, toks in enumerate(msg_token_lists)}

        # Process non-empty messages in memory-bounded batches (token budget <= 4096)
        # Prevents [B, T, V] fp32 logits/log_softmax OOM on large-vocab models (e.g. Qwen3 V=151,936).
        prefix_len = len(self.prefix_ids)
        max_tokens_per_batch = 4096
        idx_pos = 0
        while idx_pos < len(non_empty_indices):
            # Build a sub-batch respecting both self.batch_size and max_tokens_per_batch
            first_len = prefix_len + len(msg_token_lists[non_empty_indices[idx_pos]])
            sub_bs = max(1, min(self.batch_size, max_tokens_per_batch // max(first_len, 1)))
            batch_indices = non_empty_indices[idx_pos : idx_pos + sub_bs]
            seqs = [self.prefix_ids + msg_token_lists[i] for i in batch_indices]
            max_len = max(len(s) for s in seqs)
            # Shrink sub-batch if a later sequence in this slice is much longer
            while len(batch_indices) > 1 and (len(batch_indices) * max_len > max_tokens_per_batch):
                batch_indices = batch_indices[: max(1, len(batch_indices) // 2)]
                seqs = [self.prefix_ids + msg_token_lists[i] for i in batch_indices]
                max_len = max(len(s) for s in seqs)
            idx_pos += len(batch_indices)

            input_ids = torch.full(
                (len(seqs), max_len), self.pad_id, dtype=torch.long, device=device
            )
            attention_mask = torch.zeros(
                (len(seqs), max_len), dtype=torch.long, device=device
            )
            for row_idx, seq in enumerate(seqs):
                input_ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[row_idx, : len(seq)] = 1

            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits

            for row_idx, orig_idx in enumerate(batch_indices):
                seq_len = len(seqs[row_idx])
                # Message tokens live at input positions [prefix_len, seq_len - 1]
                # predicted by logits at [prefix_len - 1, seq_len - 2]
                msg_start = max(0, prefix_len - 1)
                msg_end = seq_len - 1
                if msg_end <= msg_start:
                    bits_map[orig_idx] = 0.0
                    continue
                row_logits = logits[row_idx, msg_start:msg_end, :].float()
                row_targets = input_ids[row_idx, msg_start + 1 : msg_end + 1]
                msg_nats = float(F.cross_entropy(row_logits, row_targets, reduction="sum").item())
                bits_map[orig_idx] = msg_nats / ln2

            del outputs, logits, input_ids, attention_mask

        per_item_bits = [bits_map[i] for i in range(len(messages))]
        per_item_tokens = [toks_map[i] for i in range(len(messages))]
        arr = np.array(per_item_bits, dtype=np.float64)
        tok_arr = np.array(per_item_tokens, dtype=np.float64)

        return {
            "entropy_bits_mean": float(arr.mean()),
            "entropy_bits_std": float(arr.std()),
            "receiver_tokens_mean": float(tok_arr.mean()),
            "per_item_bits": per_item_bits,
            "per_item_tokens": per_item_tokens,
        }


# ---------------------------------------------------------------------------
# 3. Train-Fitted Jeffreys-Smoothed Per-Unit Code Cross-Entropy (Stage 2+)
# ---------------------------------------------------------------------------

class JeffreysCodeEntropyScorer:
    """Factorized per-unit Jeffreys-smoothed (+0.5) prior for discrete codes.

    Fit strictly on TRAINING codes, then evaluate cross-entropy on TEST codes:
        P_u(c) = (count_train(u, c) + 0.5) / (N_train + 0.5 * A_u)
        H_test(x) = -sum_u log2 P_u(x_u)

    Atomic units must have small alphabets (FSQ scalar <= 8, RVQ stage <= 1024,
    PQ subvector <= 256, k-means slot <= 4096, PCA scalar dim).
    Never uses plug-in test-set entropy.
    """

    def __init__(self, alphabet_sizes: Sequence[int], alpha: float = 0.5) -> None:
        self.alphabet_sizes = [int(a) for a in alphabet_sizes]
        self.alpha = float(alpha)
        self.log2_probs: List[np.ndarray] = []
        self.n_train: int = 0

    def fit(self, train_codes: np.ndarray) -> "JeffreysCodeEntropyScorer":
        """Fit per-unit smoothed categorical priors on train_codes [N_train, U]."""
        codes = np.asarray(train_codes, dtype=np.int64)
        assert codes.ndim == 2, f"Expected 2D array [N, U], got {codes.shape}"
        n_train, n_units = codes.shape
        assert n_units == len(self.alphabet_sizes), (
            f"Unit count mismatch: codes has {n_units}, alphabet_sizes has {len(self.alphabet_sizes)}"
        )
        self.n_train = n_train
        self.log2_probs = []
        for u, alpha_size in enumerate(self.alphabet_sizes):
            counts = np.bincount(codes[:, u], minlength=alpha_size).astype(np.float64)
            probs = (counts + self.alpha) / (n_train + self.alpha * alpha_size)
            self.log2_probs.append(np.log2(probs))
        return self

    def score(self, test_codes: np.ndarray) -> Dict[str, Any]:
        """Score test_codes [N_test, U] under the train-fitted Jeffreys prior."""
        assert self.log2_probs, "Must call fit(train_codes) before score(test_codes)."
        codes = np.asarray(test_codes, dtype=np.int64)
        assert codes.ndim == 2 and codes.shape[1] == len(self.alphabet_sizes)
        n_test = codes.shape[0]
        per_item_bits = np.zeros(n_test, dtype=np.float64)
        per_unit_mean_bits = []
        for u, lp in enumerate(self.log2_probs):
            unit_bits = -lp[codes[:, u]]
            per_item_bits += unit_bits
            per_unit_mean_bits.append(float(unit_bits.mean()))
        return {
            "entropy_bits_mean": float(per_item_bits.mean()),
            "entropy_bits_std": float(per_item_bits.std()),
            "per_unit_mean_bits": per_unit_mean_bits,
            "per_item_bits": per_item_bits.tolist(),
        }

    def codebook_stats(self, codes: np.ndarray) -> Dict[str, float]:
        """Compute average per-unit perplexity and dead-code fraction."""
        arr = np.asarray(codes, dtype=np.int64)
        perplexities = []
        dead_fracs = []
        for u, alpha_size in enumerate(self.alphabet_sizes):
            counts = np.bincount(arr[:, u], minlength=alpha_size).astype(np.float64)
            dead_fracs.append(float((counts == 0).mean()))
            probs = counts / max(counts.sum(), 1.0)
            nz = probs[probs > 0]
            h_bits = float(-(nz * np.log2(nz)).sum())
            perplexities.append(2.0 ** h_bits)
        return {
            "mean_unit_perplexity": float(np.mean(perplexities)),
            "dead_code_pct": float(100.0 * np.mean(dead_fracs)),
        }
