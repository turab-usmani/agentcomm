# Results Log — Latent Comm (ICML 2027 Sprint, v4)

Every reported metric is logged here with config hash, GPU tier, model dtype, and date.
No numbers are ever invented or assumed; entries are populated strictly from Colab run outputs.

---

## Stage 0 — Hardware Calibration & Text Baselines (C0–C2d)

### Hardware & FP16 Safety Check (`00_setup.ipynb`)
*Date: 2026-12-17 | GPU: Tesla T4 (`14.56 GB` VRAM) | System RAM: `50.99 GB` (High-RAM OK) | Tested dtype: `float16` + `GradScaler(init_scale=1024.0)`*

| Model | `hidden_size` | Layers | Q Heads | KV Heads | `head_dim` | `vocab_size` | `nan_inf_logits` | `nan_inf_grads` | Greedy Agree | Max Logit Diff | Mean Logit Diff | Peak VRAM (GB) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---|
| `Qwen/Qwen3-0.6B` | 1024 | 28 | 16 | 8 | 128 | 151,936 | `false` | `false` | `9/10` | 2.25775 | 0.06687 | 1.40 | `float16_ok` |
| `Qwen/Qwen3-1.7B` | 2048 | 28 | 16 | 8 | 128 | 151,936 | `false` | `false` | `10/10` | 0.32220 | 0.01225 | 3.51 | `float16_ok` |
| `meta-llama/Llama-3.2-1B-Instruct` | 2048 | 16 | 32 | 8 | 64 | 128,256 | `false` | `false` | `10/10` | 0.03822 | 0.00381 | 2.52 | `float16_ok` |

*Note:* Notice `Qwen3-0.6B` has `num_attention_heads * head_dim = 2048 != hidden_size (1024)`, confirming the importance of reading `head_dim` strictly from `config.json`. All 3 models passed FP16 on T4 cleanly — `FORCE_FP32_QWEN = False` is cleared for Stage 0.

### Dataset Metadata & Hidden-State Footprint
*Pending Colab execution.*

### Text Baseline Frontier (`C0`, `C1`, `C2a`, `C2b`, `C2c`, `C2d`)

| Date | Pair | Task | Cond | B | N | EM (%) | 95% CI | NumRec (%) | Trunc (%) | Nom Bits | Ent Bits | Dtype | GPU | Config Hash |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|---|---|
| *(pending)* | | | | | | | | | | | | | | |

---

## Stage 1 — Continuous Upper Bound (`C3`, `X1`, `X2`)
*Pending Gate 0.*

## Stage 2 — Learned Discrete (`C5a`, `C5b`) & PTQ (`C4a–c`)
*Pending Gate 1.*

## Stage 3 — Multi-Seed Frontiers, Second Family, Cross-Family E2 & `C2e`
*Pending Gate 2.*

## Stage 4 — Codebook Analysis & Causal Swaps
*Pending Stage 3.*
