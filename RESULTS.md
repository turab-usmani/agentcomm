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
*Date: 2026-12-17*
* **T1 Fixed-Roster Registry:** $H_{\text{task}}(4) = 80$, $H_{\text{task}}(8) = 160$, $H_{\text{task}}(16) = 320$ bits; `train = 15,000` (5k/N), `val = 1,500` (500/N), `test = 2,000` per $N$ (6k total).
* **T2 Split GSM8K:** Raw train `7,473` → dropped `79` (<2 sents) and `3,056` (digit in question) → kept `4,338` (`train = 3,905`, `val = 433`). Raw test `1,319` → dropped `16` (<2 sents) and `553` (digit in question) → kept `750`.
* **Estimated FP16 Sender Hidden-State Cache (all splits):** `Qwen/Qwen3-1.7B = 16.892 GB`, `meta-llama/Llama-3.2-1B-Instruct = 15.370 GB` (fits comfortably in 50.99 GB High-RAM per active task).

### Text Baseline Frontier (`C0`, `C1`, `C2a`, `C2b`, `C2c`, `C2d`) — Headline Summary
*Date: 2026-12-17 | GPU: A100 | Dtype: `bfloat16` | Full 183-row log saved on Drive (`stage0_results.jsonl`)*

| Pair | Task | C0 EM (%) | C1 EM (%) | C1 − C0 | C1 Nom / Ent Bits | Best Text @ B=16 EM (%) | Best Text @ B=64 EM (%) | Best Text @ B=128 EM (%) | C1 NumRec (%) | C1 Trunc (%) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `qwen3_1.7b` | `t1_N4` | 1.9 | 97.0 | **+95.1** | 1375.8 / 221.1 | 19.1 (`C2d`) | 71.8 (`C2b`) | 97.4 (`C2b`) | - | - |
| `qwen3_1.7b` | `t1_N8` | 2.6 | 91.2 | **+88.6** | 2768.6 / 365.6 | 10.2 (`C2d`) | 30.8 (`C2b`) | 69.2 (`C2b`) | - | - |
| `qwen3_1.7b` | `t1_N16` | 2.1 | 82.3 | **+80.2** | 5569.8 / 646.9 | 6.8 (`C2a`) | 18.0 (`C2b`) | 39.2 (`C2b`) | - | - |
| `qwen3_1.7b` | `t2` | 2.0 | 68.1 | **+66.1** | 849.2 / 183.8 | 9.8 (`C2a`) | 60.2 (`C2b`) | 70.0 (`C2b`) | 98.9 | **7.3** (→384) |
| `llama3.2_1b` | `t1_N4` | 1.8 | 49.2 | **+47.4** | 1220.7 / 229.0 | 28.2 (`C2d`) | 44.0 (`C2b`) | 49.4 (`C2b`) | - | - |
| `llama3.2_1b` | `t1_N8` | 2.1 | 59.7 | **+57.6** | 2458.2 / 377.9 | 14.8 (`C2d`) | 30.9 (`C2d`) | 51.2 (`C2b`) | - | - |
| `llama3.2_1b` | `t1_N16` | 1.7 | 54.9 | **+53.2** | 4948.5 / 657.2 | 7.7 (`C2d`) | 16.4 (`C2d`) | 28.0 (`C2b`) | - | - |
| `llama3.2_1b` | `t2` | 1.1 | 40.1 | **+39.0** | 798.7 / 176.4 | 5.8 (`C2a`) | 40.0 (`C2b`) | 42.8 (`C2b`) | 93.8 | 1.3 |
| `e2_qwen_to_llama` | `t1_N4` | 1.8 | 49.2 | **+47.4** | 1375.8 / 229.0 | 25.1 (`C2d`) | 54.8 (`C2a`) | 51.8 (`C2a`) | - | - |
| `e2_qwen_to_llama` | `t1_N8` | 2.1 | 59.7 | **+57.6** | 2768.6 / 377.9 | 13.0 (`C2d`) | 31.6 (`C2a`) | 47.2 (`C2b`) | - | - |
| `e2_qwen_to_llama` | `t1_N16` | 1.7 | 54.9 | **+53.2** | 5569.8 / 657.2 | 7.6 (`C2a`) | 16.2 (`C2a`) | 29.2 (`C2a`) | - | - |
| `e2_qwen_to_llama` | `t2` | 1.1 | 40.1 | **+39.0** | 849.2 / 176.4 | 7.8 (`C2a`) | 38.4 (`C2b`) | 42.8 (`C2b`) | 93.8 | 1.3 |

---

## Stage 1 — Continuous Upper Bound (`C3`, `X1`, `X2`)

### Attempt 1: Decoder Variant A (Soft-Token Injection, 3 epochs, `lr=1e-4`, `SepW=0.0`)
*Date: 2026-12-17 | GPU: L4 (`bfloat16`) | `Qwen/Qwen3-1.7B -> Qwen/Qwen3-1.7B`*

| Task | Cond | M | Layer | Dec | SepW | N | EM (%) | 95% CI | NormGain | X1 Gap (pt) | NumRec (%) | NormRatio | s/step | ex/s | GPU |
|---|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `t2` | `C3` | 16 | `last` | A | 0.0 | 750 | 1.6 | [0.8, 2.5] | -0.006 | -0.3 | 16.0 | 1.04 | 1.38 | 3.0 | L4 |
| `t2` | `C3` | 16 | `two_thirds` | A | 0.0 | 750 | 0.8 | [0.3, 1.5] | -0.018 | -0.3 | 13.7 | 1.06 | 1.39 | 3.0 | L4 |
| `t2` | `C3` | 4 | `last` | A | 0.0 | 750 | 2.0 | [1.1, 3.1] | 0.000 | +0.3 | 14.1 | 1.04 | 1.31 | 3.0 | L4 |
| `t2` | `C3` | 4 | `two_thirds` | A | 0.0 | 750 | 2.5 | [1.5, 3.6] | 0.008 | +1.3 | 13.6 | 1.04 | 1.31 | 3.0 | L4 |
| `t1_N4` | `C3` | 16 | `last` | A | 0.0 | 500 | 9.4 | [6.8, 12.0] | 0.079 | +7.0 | - | 1.08 | 0.37 | 101.2 | L4 |
| `t1_N8` | `C3` | 16 | `last` | A | 0.0 | 500 | 5.4 | [3.6, 7.6] | 0.032 | +2.8 | - | 1.08 | 0.37 | 110.4 | L4 |
| `t1_N16` | `C3` | 16 | `last` | A | 0.0 | 500 | 4.4 | [2.8, 6.2] | 0.029 | +1.6 | - | 1.08 | 0.37 | 102.9 | L4 |

*(Full `X1`/`X2` rows stored in `stage1_results.jsonl`; `X1` EM was 1.1–1.9% on T2 and 2.4–2.8% on T1; `X2` EM was 0.3–1.2% on T2 and 2.0–3.2% on T1.)*

### Attempt 2 (Gate 1 Fix): Decoder Variant B (Deep Soft-KV) + $\mathcal{L}_{\text{sep}}$ (`sep=0.2`, `lr=3e-4`, 5 ep T1 / 8 ep T2)
*Date: 2026-12-18 | GPU: L4 (`bfloat16`) | `Qwen/Qwen3-1.7B -> Qwen/Qwen3-1.7B` | Variant B `--smoke` grad check passed*

| Task | Cond | M | Layer | Dec | SepW | N | EM (%) | 95% CI | NormGain | X1 Gap (pt) | NumRec (%) | NormRatio | s/step | ex/s | GPU |
|---|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `t1_N4` | `C3` | 16 | `last` | B | 0.2 | 500 | 2.6 | [1.2, 4.0] | 0.007 | +0.0 | - | 1.00 | 0.54 | 126.9 | L4 |
| `t1_N4` | `X1` | 16 | `last` | B | 0.2 | 500 | 2.6 | [1.2, 4.2] | 0.007 | - | - | 1.00 | 0.54 | 148.8 | L4 |
| `t1_N4` | `X2` | 16 | `last` | B | 0.2 | 500 | 0.0 | [0.0, 0.0] | -0.020 | - | - | 0.99 | 0.54 | 101.2 | L4 |
| `t1_N8` | `C3` | 16 | `last` | B | 0.2 | 500 | 2.4 | [1.2, 3.8] | -0.002 | +0.2 | - | 1.00 | 0.54 | 149.2 | L4 |
| `t1_N16` | `C3` | 16 | `last` | B | 0.2 | 500 | 2.8 | [1.4, 4.2] | 0.009 | -1.2 | - | 1.00 | 0.54 | 139.7 | L4 |
| `t2` | `C3` | 16 | `last` | B | 0.2 | 750 | 1.6 | [0.8, 2.5] | -0.006 | +0.3 | 16.0 | 1.00 | 1.72 | 3.1 | L4 |
| `t2` | `X1` | 16 | `last` | B | 0.2 | 750 | 1.3 | [0.5, 2.3] | -0.010 | - | 13.2 | 1.00 | 1.72 | 3.1 | L4 |
| `t2` | `X2` | 16 | `last` | B | 0.2 | 750 | 1.5 | [0.7, 2.4] | -0.008 | - | 9.7 | 1.00 | 1.72 | 3.1 | L4 |

## Stage 2 — Learned Discrete (`C5a`, `C5b`) & PTQ (`C4a–c`)
*Pending Gate 1.*

## Stage 3 — Multi-Seed Frontiers, Second Family, Cross-Family E2 & `C2e`
*Pending Gate 2.*

## Stage 4 — Codebook Analysis & Causal Swaps
*Pending Stage 3.*
