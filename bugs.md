# Bugs & Fixes Log

Brief running history of bugs encountered during execution and the exact code changes made to resolve them.

---

### 1. Colab Python 3.13 / NumPy 2.2+ `AttributeError` (`_no_nep50_warning`)
- **Date:** 2026-12-17
- **Symptom:** `AttributeError: module 'numpy' has no attribute '_no_nep50_warning'` when importing `AutoTokenizer` in `00_setup.ipynb` Cell 2.
- **Root cause:** `requirements.txt` pinned `transformers==4.51.3` and `numpy==2.0.2`, downgrading them mid-session against Colab's already-loaded NumPy 2.2+.
- **Fix:**
  - `requirements.txt`: Removed pins on Colab's pre-installed scientific stack (`numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`, `tqdm`, `psutil`, `pyyaml`); relaxed `transformers>=4.51.3`, `accelerate>=1.6.0`, `datasets>=3.5.0`, `peft>=0.15.2`, `einops>=0.8.1`, `faiss-cpu>=1.10.0`; kept `vector-quantize-pytorch==1.22.15`.
  - `notebooks/00_setup.ipynb`: Added logging of resolved package versions into `stage0_safety_check.json`.

### 2. `guard_model_vram` False Positive on `Qwen/Qwen3-1.7B`
- **Date:** 2026-12-17
- **Symptom:** `RuntimeError: ABORT: Model 'Qwen/Qwen3-1.7B' requires >=20 GB VRAM...` on Tesla T4.
- **Root cause:** `any(tag in lower for tag in ("4b", "7b", "8b", "14b"))` matched `"7b"` as a substring of `"1.7b"`.
- **Fix (`utils/hardware.py`):** Replaced substring check with `_LARGE_MODEL_RE = re.compile(r"(?<![\d.])(?:4|7|8|14|32|70)b\b", flags=re.IGNORECASE)` via `_is_4b_plus_model()`.

### 3. `run_fp16_safety_check` False `nan_inf_grads: true` on T4
- **Date:** 2026-12-17
- **Symptom:** `Qwen/Qwen3-0.6B` reported `nan_inf_logits: false`, `greedy_agreement_rate: 0.9`, yet `nan_inf_grads: true` on T4 FP16.
- **Root cause:** Dummy backward probe used `logits.pow(2).mean()` (~100 magnitude) multiplied by `GradScaler`'s default `init_scale=65536.0`, immediately overflowing FP16 (`max=65504`).
- **Fix (`utils/hardware.py`):** Updated backward probe to match real training: norm-matched soft tokens, next-token `F.cross_entropy` loss on the last 4 prompt tokens, and `GradScaler("cuda", init_scale=1024.0)`. Re-run passed 3/3 models (`Qwen3-0.6B`, `Qwen3-1.7B`, `Llama-3.2-1B-Instruct`) on T4 FP16.

### 4. CUDA OOM in `TextEntropyScorer.score_messages` on A100 (`t1_N16` `C1`)
- **Date:** 2026-12-17
- **Symptom:** `torch.OutOfMemoryError: Tried to allocate 23.84 GiB` at `shift_logits = outputs.logits[:, :-1, :].float()` on A100 80 GB.
- **Root cause:** With `eval_batch_size=128`, `seq_len≈330` (`t1_N16` full context), and Qwen3 `vocab_size=151,936`, materializing `[B, T, V]` in FP32 plus `F.log_softmax` allocated >50 GiB.
- **Fix (`bits.py`):** Added dynamic token-budget sub-batching (`max_tokens_per_batch=4096`) and replaced full-batch FP32 `log_softmax` with per-row sliced `F.cross_entropy(logits[row_idx, msg_start:msg_end].float(), targets, reduction="sum")`. Cuts peak entropy-scoring VRAM from >60 GiB to ~1.2 GiB with identical mathematical output.

### 5. `transformers 5.x` `generate()` Rejects `cache_position` Kwarg in Variant B
- **Date:** 2026-12-17
- **Symptom:** `ValueError: The following model_kwargs are not used by the model: ['cache_position']` during `verify_variant_b_equivalence` in `02_stage1.ipynb` Cell 2.
- **Root cause:** In `transformers 5.x`, `model.generate()` computes `cache_position` automatically from `past_key_values` and rejects passing `cache_position` as a top-level kwarg (unlike `model.forward()`).
- **Fix (`models/interface.py`, `eval.py`):** Removed `cache_position=` from `model.generate()` calls while keeping explicit `cache_position` and `position_ids` in `model.forward()`.

### 6. Stage 1 Audit Fixes (Variant B SDPA/Checkpointing, `transformers 5.x` Cache Norm, Eval Deduplication)
- **Date:** 2026-12-17
- **Issues caught & fixed:**
  1. `models/interface.py` (`verify_variant_b_equivalence`): In `bfloat16` (7-bit mantissa), cuBLAS matmul reduction order differs between `batch=2` and `batch=1`, producing `~0.48–0.53` logit drift even on the **unpadded** item (`item 1`). Fixed by temporarily casting the smoke model (`Qwen3-0.6B`, ~2.4 GB) to `float32` inside `verify_variant_b_equivalence` (restoring `orig_dtype` in `finally:`) and enforcing the strict `tol = 1e-2` and `2/2` greedy match.
  2. `models/interface.py` (`estimate_receiver_norms`): Added `transformers 5.x` `pkv.layers[i].keys/values` support (previously only checked 4.x `pkv.key_cache`).
  3. `train.py`: Disabled gradient checkpointing when `decoder == "B"` (since `torch.utils.checkpoint` cannot trace gradients through `DynamicCache` objects) and switched Variant B training forward to `use_cache=False`.
  4. `eval.py` & `02_stage1.ipynb`: Added resume-safe skip check in `eval.py` (`--force-rerun` to override) so re-running Cell 4 after a disconnect never duplicates rows in `stage1_results.jsonl`.
