"""Evaluation script for trained Latent Comm interfaces (C3, X1 swapped, X2 zero).

Implements Research Plan v4:
- Evaluates any checkpoint from train.py under:
    * C3: true sender hidden states
    * X1: deterministically swapped message (rolled by +1 across test set; mandatory content-use control)
    * X2: zero latent vector (mandatory constant-message control)
- Computes:
    * EM & 95% bootstrap CI
    * Normalized Gain = (acc - C0) / (C1 - C0) (auto-reads C0/C1 from stage0_results.jsonl)
    * Content-Use Gap = acc(C3) - acc(X1)
    * T2 Number Recall & Exact Number Fidelity (with max_new_tokens=384 per Gate 0 decision)
    * Embedding/KV norm ratio, wall-clock & throughput (examples/sec)
- Appends structured JSONL records to Drive/results/stage1_results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

from baselines.text_conditions import (
    bootstrap_ci95,
    build_receiver_prompt,
    format_chat_prompt,
    score_t1_em,
    score_t2_item,
)
from models.interface import CommunicationInterface, kv_list_to_dynamic_cache
from models.shared_model import (
    CachedHiddenStateDataset,
    cache_sender_hidden_states,
    collate_hidden_states,
    get_split_files,
    load_frozen_backbone,
    read_jsonl,
    unload_backbone,
)
from train import SOFT_TOKEN_SENTINEL
from utils.hardware import (
    append_jsonl,
    detect_hardware,
    get_paths,
    load_checkpoint,
    set_seed,
)


def lookup_c0_c1(
    stage0_jsonl: Path,
    sender: str,
    receiver: str,
    task_key: str,
) -> Tuple[Optional[float], Optional[float]]:
    """Lookup C0 and C1 EM from Stage 0 results JSONL for Normalized Gain computation."""
    if not stage0_jsonl.exists():
        return None, None
    c0, c1 = None, None
    for row in read_jsonl(stage0_jsonl):
        if row.get("sender") == sender and row.get("receiver") == receiver and row.get("task_key") == task_key:
            if row.get("condition") == "C0":
                c0 = float(row["em"])
            elif row.get("condition") == "C1":
                c1 = float(row["em"])
    return c0, c1


@torch.no_grad()
def batched_generate_with_latent(
    model: Any,
    tokenizer: Any,
    receiver_name: str,
    task: str,
    interface: CommunicationInterface,
    z_all: torch.Tensor,
    items: List[Dict[str, Any]],
    max_new_tokens: int,
    batch_size: int,
    model_dtype: torch.dtype,
    desc: str = "Eval",
) -> Tuple[List[str], List[int], float]:
    """Batched left-padded KV-cached generation for Variant A (soft tokens) or Variant B (soft KV)."""
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    embed_layer = model.get_input_embeddings()
    pad_embed = embed_layer(torch.tensor([pad_id], dtype=torch.long, device=device))[0]

    outputs_text: List[str] = []
    gen_lengths: List[int] = []
    norm_ratios: List[float] = []

    for start in tqdm(range(0, len(items), batch_size), desc=desc, leave=False):
        batch_items = items[start : start + batch_size]
        z_batch = z_all[start : start + batch_size].to(device, dtype=torch.float32)
        decoded, ratio = interface.decode(z_batch, target_dtype=model_dtype)
        norm_ratios.append(ratio)

        if interface.decoder_variant == "A":
            seq_embeds: List[torch.Tensor] = []
            for i, item in enumerate(batch_items):
                prompt_with_sentinel = format_chat_prompt(
                    tokenizer,
                    build_receiver_prompt(task, SOFT_TOKEN_SENTINEL, item["receiver_question"]),
                    receiver_name,
                )
                prefix_text, suffix_text = prompt_with_sentinel.split(SOFT_TOKEN_SENTINEL, 1)
                prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
                suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
                p_emb = embed_layer(torch.tensor(prefix_ids, dtype=torch.long, device=device))
                s_emb = embed_layer(torch.tensor(suffix_ids, dtype=torch.long, device=device))
                seq_embeds.append(torch.cat([p_emb, decoded[i], s_emb], dim=0))

            max_len = max(e.size(0) for e in seq_embeds)
            bs = len(seq_embeds)
            d_dst = seq_embeds[0].size(-1)
            batch_embeds = pad_embed.view(1, 1, d_dst).expand(bs, max_len, d_dst).clone()
            batch_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
            for i, emb in enumerate(seq_embeds):
                L = emb.size(0)
                # Left-pad for generation
                batch_embeds[i, max_len - L :] = emb
                batch_mask[i, max_len - L :] = 1

            gen_ids = model.generate(
                inputs_embeds=batch_embeds,
                attention_mask=batch_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            # With inputs_embeds, HF generate returns ONLY newly generated tokens
            new_tokens = gen_ids
        else:
            # Variant B: Deep Soft-KV Injection
            prompts = [
                format_chat_prompt(
                    tokenizer,
                    build_receiver_prompt(task, None, item["receiver_question"]),
                    receiver_name,
                )
                for item in batch_items
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            prompt_len = enc["input_ids"].shape[1]
            m = interface.num_slots
            prefix_mask = torch.ones((len(batch_items), m), dtype=enc["attention_mask"].dtype, device=device)
            full_mask = torch.cat([prefix_mask, enc["attention_mask"]], dim=1)

            gen_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=full_mask,
                past_key_values=kv_list_to_dynamic_cache(decoded),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            new_tokens = gen_ids[:, prompt_len:]

        for row in new_tokens:
            tok_list = row.tolist()
            valid_len = 0
            for tid in tok_list:
                if tid == pad_id or tid == eos_id:
                    break
                valid_len += 1
            gen_lengths.append(valid_len)
        decoded_texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        outputs_text.extend([t.strip() for t in decoded_texts])

    tokenizer.padding_side = orig_pad_side
    return outputs_text, gen_lengths, float(np.mean(norm_ratios)) if norm_ratios else 1.0


@torch.no_grad()
def encode_dataset_latents(
    interface: CommunicationInterface,
    dataset: CachedHiddenStateDataset,
    batch_size: int = 64,
) -> torch.Tensor:
    """Encode all sender hidden states in a test split -> z_all [N, M, d_c] on CPU FP32."""
    interface.eval()
    zs: List[torch.Tensor] = []
    for start in range(0, len(dataset), batch_size):
        batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        h_pad, h_mask, _ = collate_hidden_states(batch)
        z, _, _ = interface.encode(h_pad.to("cuda"), h_mask.to("cuda"))
        zs.append(z.cpu())
    return torch.cat(zs, dim=0)


def evaluate_checkpoint(
    checkpoint_path: Path,
    subset_500: bool = False,
    t2_max_new_tokens: int = 384,
    results_jsonl: Optional[Path] = None,
    seed: int = 42,
    force_fp32: bool = False,
    force_rerun: bool = False,
) -> List[Dict[str, Any]]:
    set_seed(seed)
    paths = get_paths()
    ckpt = load_checkpoint(checkpoint_path, restore_rng=False)
    assert ckpt is not None, f"Checkpoint not found: {checkpoint_path}"
    meta = ckpt["meta"]

    task = meta["task"]
    sender = meta["sender"]
    receiver = meta["receiver"]
    layer = meta["layer"]
    smoke = bool(meta.get("smoke", False))

    out_jsonl = results_jsonl or (
        paths["results_dir"] / ("stage1_smoke_results.jsonl" if smoke else "stage1_results.jsonl")
    )
    existing_done = set()
    if out_jsonl.exists() and not force_rerun:
        for r in read_jsonl(out_jsonl):
            existing_done.add((r.get("run_name"), r.get("task_key"), r.get("condition")))

    split_files = get_split_files(paths["data_dir"], task, smoke=smoke)
    prefix = f"{task}_smoke" if smoke else task
    if task == "t1":
        if meta.get("filter_t1_n") is not None:
            eval_split_keys = [f"{prefix}_test_N{meta['filter_t1_n']}"]
        else:
            eval_split_keys = [f"{prefix}_test_N4", f"{prefix}_test_N8", f"{prefix}_test_N16"]
    else:
        eval_split_keys = [f"{prefix}_test"]

    # Skip loading model entirely if all splits for this run are already evaluated
    pending_splits = []
    for sk in eval_split_keys:
        tk = f"t1_{sk.split('_')[-1]}" if task == "t1" else "t2"
        if (meta["run_name"], tk, "C3") not in existing_done:
            pending_splits.append(sk)
    if not pending_splits:
        print(f"[Skip] All eval splits already logged for {meta['run_name']} in {out_jsonl}")
        return []
    eval_split_keys = pending_splits

    profile = detect_hardware(receiver)
    is_homogeneous = sender == receiver

    # Ensure test hidden states are cached (strict one-model rule for E2)
    cache_paths: Dict[str, Path] = {}
    if not is_homogeneous:
        for sk in eval_split_keys:
            res = cache_sender_hidden_states(sender, sk, read_jsonl(split_files[sk]), [layer], profile)
            cache_paths[sk] = res[layer]

    model, tokenizer, profile, recv_cfg = load_frozen_backbone(receiver, profile, force_fp32=force_fp32)

    if int(meta.get("receiver_lora_r", 0)) > 0:
        from peft import LoraConfig, get_peft_model

        r_val = int(meta["receiver_lora_r"])
        lora_cfg = LoraConfig(
            r=r_val,
            lora_alpha=2 * r_val,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        assert "lora_state_dict" in ckpt, "Checkpoint missing lora_state_dict!"
        model.load_state_dict(ckpt["lora_state_dict"], strict=False)
        model.eval()

    if is_homogeneous:
        for sk in eval_split_keys:
            res = cache_sender_hidden_states(
                sender, sk, read_jsonl(split_files[sk]), [layer], profile,
                model=model, tokenizer=tokenizer,
            )
            cache_paths[sk] = res[layer]

    interface = CommunicationInterface(
        d_src=int(meta["d_src"]),
        receiver_cfg=recv_cfg,
        num_slots=int(meta["M"]),
        d_c=int(meta["d_c"]),
        decoder_variant=meta["decoder"],
        quantizer_type=meta["quantizer"],
        embed_mean_norm=float(meta["embed_mean_norm"]),
        kv_mean_norm=float(meta["kv_mean_norm"]),
        kv_stride=int(meta.get("kv_stride", 1)),
        zero_init_gate=bool(meta.get("zero_init_gate", False)),
    ).to("cuda", dtype=torch.float32)
    interface.load_state_dict(ckpt["interface_state_dict"])
    interface.eval()

    stage0_jsonl = paths["results_dir"] / "stage0_results.jsonl"

    records: List[Dict[str, Any]] = []

    for sk in eval_split_keys:
        rows = read_jsonl(split_files[sk])
        ds = CachedHiddenStateDataset(rows, cache_paths[sk])
        if subset_500 and len(rows) > 500:
            rows = rows[:500]
            # Slice dataset cleanly by taking first 500 items
            z_all = encode_dataset_latents(interface, ds)[:500]
        else:
            z_all = encode_dataset_latents(interface, ds)

        # Normalize task_key for Stage 0 lookup ('t1_N4', 't1_N8', 't1_N16', 't2')
        if task == "t1":
            n_val = sk.split("_")[-1]  # N4, N8, N16
            task_key = f"t1_{n_val}"
            max_new = 32
        else:
            task_key = "t2"
            max_new = t2_max_new_tokens

        c0_em, c1_em = lookup_c0_c1(stage0_jsonl, sender, receiver, task_key)

        # Evaluate C3 (true), X1 (swapped), X2 (zero)
        cond_latents = {
            "C3": z_all,
            "X1": torch.roll(z_all, shifts=1, dims=0),
            "X2": torch.zeros_like(z_all),
        }

        em_by_cond: Dict[str, float] = {}
        temp_rows: Dict[str, Dict[str, Any]] = {}

        for cond_name, z_cond in cond_latents.items():
            t0 = time.time()
            preds, gen_lens, norm_ratio = batched_generate_with_latent(
                model=model,
                tokenizer=tokenizer,
                receiver_name=receiver,
                task=task,
                interface=interface,
                z_all=z_cond,
                items=rows,
                max_new_tokens=max_new,
                batch_size=profile.eval_batch_size,
                model_dtype=profile.model_dtype,
                desc=f"{meta['run_name']} {task_key} {cond_name}",
            )
            wall_sec = round(time.time() - t0, 2)

            if task == "t1":
                em_vals = [float(score_t1_em(p, r["answer"])) for p, r in zip(preds, rows)]
                em_mean = float(np.mean(em_vals))
                em_ci = bootstrap_ci95(em_vals, seed=seed)
                num_recall = None
                exact_fid = None
                trunc_rate = None
            else:
                scored = [
                    score_t2_item(p, r["answer"], r["sender_numbers"], gl, max_new)
                    for p, r, gl in zip(preds, rows, gen_lens)
                ]
                em_vals = [x["em"] for x in scored]
                em_mean = float(np.mean(em_vals))
                em_ci = bootstrap_ci95(em_vals, seed=seed)
                num_recall = round(float(np.mean([x["number_recall"] for x in scored])), 4)
                exact_fid = round(float(np.mean([x["exact_number_fidelity"] for x in scored])), 4)
                trunc_rate = round(float(np.mean([x["truncated_without_answer"] for x in scored])), 4)

            em_by_cond[cond_name] = em_mean
            norm_gain = None
            if c0_em is not None and c1_em is not None and (c1_em - c0_em) > 1e-6:
                norm_gain = round((em_mean - c0_em) / (c1_em - c0_em), 4)

            temp_rows[cond_name] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": "stage1",
                "run_name": meta["run_name"],
                "checkpoint": str(checkpoint_path),
                "sender": sender,
                "receiver": receiver,
                "task_key": task_key,
                "condition": cond_name,
                "M": meta["M"],
                "layer": layer,
                "decoder": f"{meta['decoder']}_zg" if meta.get("zero_init_gate") else meta["decoder"],
                "receiver_lora_r": int(meta.get("receiver_lora_r", 0)),
                "sep_loss_weight": meta["sep_loss_weight"],
                "n_examples": len(rows),
                "em": round(em_mean, 4),
                "em_ci95": list(em_ci),
                "c0_em": c0_em,
                "c1_em": c1_em,
                "normalized_gain": norm_gain,
                "number_recall": num_recall,
                "exact_number_fidelity": exact_fid,
                "truncation_rate": trunc_rate,
                "norm_ratio": round(norm_ratio, 4),
                "max_new_tokens": max_new,
                "gpu_name": profile.gpu_name,
                "gpu_tier": profile.gpu_tier,
                "model_dtype": profile.model_dtype_str,
                "wall_time_sec": wall_sec,
                "examples_per_sec": round(len(rows) / max(wall_sec, 1e-3), 2),
                "train_sec_per_step": ckpt.get("sec_per_step"),
                "config_hash": meta["config_hash"],
                "seed": meta["seed"],
            }

        content_use_gap = round(em_by_cond["C3"] - em_by_cond["X1"], 4)
        for cond_name in ("C3", "X1", "X2"):
            rec = temp_rows[cond_name]
            rec["content_use_gap"] = content_use_gap if cond_name == "C3" else None
            append_jsonl(out_jsonl, rec)
            records.append(rec)
            print(
                f"[Stage1 Eval] {task_key:6s} | {cond_name} | M={meta['M']:2d} L={layer:10s} dec={meta['decoder']} | "
                f"EM={100*rec['em']:5.1f}% | norm_gain={rec['normalized_gain']} | "
                f"X1_gap={f'{100*content_use_gap:+.1f}pt' if cond_name == 'C3' else '-':>8s} | "
                f"num_rec={rec['number_recall']} | norm_r={rec['norm_ratio']:.2f} | {rec['wall_time_sec']:.1f}s"
            )

    unload_backbone(model)
    return records


def format_stage1_summary_markdown(results_jsonl: Path) -> str:
    """Render compact Stage 1 Markdown summary table for paste-back."""
    if not results_jsonl.exists():
        return "No Stage 1 results found."
    rows = read_jsonl(results_jsonl)
    lines = [
        "| Task | Cond | M | Layer | Dec | LoRA | SepW | N | EM (%) | 95% CI | NormGain | X1 Gap (pt) | NumRec (%) | NormRatio | s/step | ex/s | GPU |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ci = f"[{100*r['em_ci95'][0]:.1f}, {100*r['em_ci95'][1]:.1f}]"
        ng = f"{r['normalized_gain']:.3f}" if r.get("normalized_gain") is not None else "-"
        gap = f"{100*r['content_use_gap']:+.1f}" if r.get("content_use_gap") is not None else "-"
        nr = f"{100*r['number_recall']:.1f}" if r.get("number_recall") is not None else "-"
        sps = f"{r['train_sec_per_step']:.2f}" if r.get("train_sec_per_step") is not None else "-"
        lora_r = r.get("receiver_lora_r", 0)
        lines.append(
            f"| {r['task_key']} | {r['condition']} | {r['M']} | {r['layer']} | {r['decoder']} | "
            f"{lora_r} | {r['sep_loss_weight']} | {r['n_examples']} | {100*r['em']:.1f} | {ci} | {ng} | {gap} | "
            f"{nr} | {r['norm_ratio']:.2f} | {sps} | {r['examples_per_sec']:.1f} | {r['gpu_tier']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Latent Comm checkpoint (C3, X1, X2).")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or latest.pt.")
    parser.add_argument("--subset-500", action="store_true")
    parser.add_argument("--t2-max-new-tokens", type=int, default=384)
    parser.add_argument("--results-file", type=str, default=None, help="Optional custom JSONL output path.")
    parser.add_argument("--force-fp32", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=Path(args.checkpoint),
        subset_500=args.subset_500,
        t2_max_new_tokens=args.t2_max_new_tokens,
        results_jsonl=Path(args.results_file) if args.results_file else None,
        seed=args.seed,
        force_fp32=args.force_fp32,
        force_rerun=args.force_rerun,
    )


if __name__ == "__main__":
    main()
