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

## Gate 0 (Target: Dec 16, 2026)
*Pending Stage 0 results.*
