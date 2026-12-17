# Decisions Log — Latent Comm (ICML 2027 Sprint, v4)

Every gate decision (**GO / FIX / PIVOT / STOP**) and plan deviation is recorded here with date and numeric rationale.

---

## 2026-12-13 — Plan v4 Freeze & T1 Exact-Entropy Finalization

- **Decision:** Frozen Research Plan v4 for ICML 2027 sprint (Abstract: Jan 14, 2027 AoE; Paper: Jan 22, 2027 AoE).
- **T1 Exact-Entropy Specification:**
  - Nested fixed rosters:
    - $R_4$: `["Alice", "Bob", "Carol", "David"]`
    - $R_8$: $R_4 \cup$ `["Elena", "Frank", "Grace", "Henry"]`
    - $R_{16}$: $R_8 \cup$ `["Iris", "Jack", "Karen", "Liam", "Maya", "Noah", "Olga", "Paul"]`
  - Uniform independent attribute vocabularies:
    - `colors`: 16 ($\log_2 16 = 4$ bits)
    - `cities`: 64 ($\log_2 64 = 6$ bits)
    - `codes`: 1024 four-digit integers `1000..2023` ($\log_2 1024 = 10$ bits; avoids leading-zero formatting ambiguity)
  - Exact information limits:
    - 20 bits/entity $\implies H_{\text{task}}(4) = 80$, $H_{\text{task}}(8) = 160$, $H_{\text{task}}(16) = 320$ bits ($H_{\text{task}}(8) \in [128, 256]$ confirmed).
    - Per-question answer entropy: color = 4.0 bits, city = 6.0 bits, code = 10.0 bits; expected $\mathbb{E}[H(A \mid Q)] = 20/3 \approx 6.667$ bits.
  - Dataset sizing: 15,000 train mixture (5,000 per $N$), 1,500 val (500 per $N$), 2,000 test per $N$ (6,000 total).
- **Hardware & Safety Guardrails:**
  - Effective batch size locked at 16 across T4/L4/A100/G4; CPU/TPU abort loudly; `Qwen3-4B` blocked on VRAM < 20 GB.
  - Strict T4-only FP32 fallback ladder ready for `Qwen3-1.7B` if Stage 0 FP16 safety check detects instability and no L4/G4/A100 is available.
  - E2 cross-family text evaluation strictly loads one frozen LLM at a time (caches `Qwen3-1.7B` sender messages, unloads, then loads `Llama-3.2-1B-Instruct`).

---

## 2026-12-17 — Gate 0: **GO**

- **Decision:** **GO** to Stage 1 (Continuous Upper Bound `C3`).
- **Numeric justification (criterion: `C1 - C0 >= 20` pts on T1 & T2; `C2c/C2d @ B<=16` must not saturate `C1`):**
  - `qwen3_1.7b`: `C1 - C0` = **+95.1** (`t1_N4`), **+88.6** (`t1_N8`), **+80.2** (`t1_N16`), **+66.1** (`t2`).
  - `llama3.2_1b`: `C1 - C0` = **+47.4** (`t1_N4`), **+57.6** (`t1_N8`), **+53.2** (`t1_N16`), **+39.0** (`t2`).
  - `e2_qwen_to_llama`: `C1 - C0` = **+47.4** (`t1_N4`), **+57.6** (`t1_N8`), **+53.2** (`t1_N16`), **+39.0** (`t2`).
  - At `B <= 16`, best text is far below `C1` everywhere (max 28.2% vs 49.2% on `llama3.2_1b t1_N4`; 9.8% vs 68.1% on `qwen3_1.7b t2`).
- **T2 `max_new_tokens` Decision:** `qwen3_1.7b` T2 `C1` triggered the >2% truncation check (7.3% without `####` marker even at 384). Per Section 0, lock `max_new_tokens = 384` for all T2 evaluations in Stages 1–4.
- **FP16-on-T4 Decision:** All 3 models (`Qwen3-0.6B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) passed the T4 FP16 finite-logit/grad + greedy-agreement check (`float16_ok`), so T4 FP32 fallback is not needed.
- **Text Baseline Note:** On T1, unlabeled `C2c`/`C2d` (`Alice:red,Tokyo,1042;`) plateaued near ~34% (~1/3 of attributes) on Qwen3, and `Llama-3.2-1B` struggled with 3-shot `C2c` on T1 (0–2.8%), making `C2b` (labeled raw truncation) and `C2a` (summary) the strongest text baselines on T1. Document this transparently in the paper and compare learned channels against `max(C2a, C2b, C2c, C2d)` at equal bits so our comparison is strictly conservative.

---

## Gate 1 (Hard ICML Deadline: Dec 19, 2026)
*Pending Stage 1 results.*
