"""Resumable training script for Latent Comm interfaces (Research Plan v4, Stage 1+).

Key rules enforced:
- Effective batch size ALWAYS locked at 16 (micro_batch_size * grad_accum_steps == 16),
  dynamically adapting if resumed on a different GPU tier.
- Trainable weights (encoder, quantizer, decoder) strictly FP32; frozen LLM in profile dtype.
- One frozen LLM object in VRAM per run (sender hidden states pre-cached in CPU RAM).
- Cross-GPU resumable Drive checkpoints every 12 minutes (only trainable FP32 weights,
  optimizer, scheduler, RNG, step/epoch — never frozen LLM weights).
- Supports Decoder Variant A (soft-token) & Variant B (deep soft-KV) + L_sep anti-ignore loss.
- Supports --smoke (Qwen3-0.6B, 50 examples, 20 steps, plus mandatory Variant B equivalence test).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from baselines.text_conditions import build_receiver_prompt, format_chat_prompt
from models.interface import (
    CommunicationInterface,
    compute_separation_loss,
    estimate_receiver_norms,
    kv_list_to_dynamic_cache,
    verify_variant_b_equivalence,
)
from models.shared_model import (
    CachedHiddenStateDataset,
    cache_sender_hidden_states,
    collate_hidden_states,
    get_hidden_cache_paths,
    get_split_files,
    load_frozen_backbone,
    read_jsonl,
    unload_backbone,
)
from utils.hardware import (
    EFFECTIVE_BATCH_SIZE,
    HardwareProfile,
    TimeBasedCheckpointer,
    compute_config_hash,
    detect_hardware,
    get_paths,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


SOFT_TOKEN_SENTINEL = "<<LATENT_MSG_SLOT>>"


def _safe_tag(s: str) -> str:
    return s.split("/")[-1].replace(".", "_").replace("-", "_")


def build_run_name(
    task: str,
    sender: str,
    receiver: str,
    quantizer: str,
    num_slots: int,
    layer: str,
    decoder: str,
    sep_weight: float,
    seed: int,
    smoke: bool = False,
    filter_t1_n: Optional[int] = None,
    zero_init_gate: bool = False,
    receiver_lora_r: int = 0,
) -> str:
    parts = [
        "smoke" if smoke else "run",
        f"{task}_N{filter_t1_n}" if (task == "t1" and filter_t1_n is not None) else task,
        f"{_safe_tag(sender)}_to_{_safe_tag(receiver)}",
        f"q-{quantizer}",
        f"M{num_slots}",
        f"L-{layer}",
        f"dec-{decoder.upper()}{'_zgate' if zero_init_gate else ''}",
        f"sep-{sep_weight:g}",
    ]
    if receiver_lora_r > 0:
        parts.append(f"rlora-r{receiver_lora_r}")
    parts.append(f"s{seed}")
    return "__".join(parts)


def get_target_text(task: str, item: Dict[str, Any], eos_token: str) -> str:
    if task == "t1":
        return f"{item['answer']}{eos_token}"
    # T2: supervise full GSM8K CoT + '#### <answer>' so receiver learns to decode numbers & solve
    return f"{item['full_solution']}{eos_token}"


def forward_receiver_loss(
    model: Any,
    tokenizer: Any,
    receiver_name: str,
    task: str,
    interface: CommunicationInterface,
    z: torch.Tensor,
    items: List[Dict[str, Any]],
    model_dtype: torch.dtype,
) -> Tuple[torch.Tensor, float]:
    """Compute per-item teacher-forced CE loss [B] and norm_ratio for Variant A or B."""
    device = z.device
    bs = len(items)
    eos_tok = tokenizer.eos_token or ""
    pad_id = tokenizer.pad_token_id

    decoded, norm_ratio = interface.decode(z, target_dtype=model_dtype)

    if interface.decoder_variant == "A":
        # decoded: [B, M, d_dst]
        embed_layer = model.get_input_embeddings()
        seq_embeds: List[torch.Tensor] = []
        seq_labels: List[List[int]] = []

        for i, item in enumerate(items):
            prompt_with_sentinel = format_chat_prompt(
                tokenizer,
                build_receiver_prompt(task, SOFT_TOKEN_SENTINEL, item["receiver_question"]),
                receiver_name,
            )
            prefix_text, suffix_text = prompt_with_sentinel.split(SOFT_TOKEN_SENTINEL, 1)
            prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
            suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
            target_ids = tokenizer.encode(get_target_text(task, item, eos_tok), add_special_tokens=False)

            p_emb = embed_layer(torch.tensor(prefix_ids, dtype=torch.long, device=device))
            s_emb = embed_layer(torch.tensor(suffix_ids, dtype=torch.long, device=device))
            t_emb = embed_layer(torch.tensor(target_ids, dtype=torch.long, device=device))
            full_emb = torch.cat([p_emb, decoded[i], s_emb, t_emb], dim=0)
            seq_embeds.append(full_emb)

            lbl = [-100] * (len(prefix_ids) + interface.num_slots + len(suffix_ids)) + target_ids
            seq_labels.append(lbl)

        max_len = max(e.size(0) for e in seq_embeds)
        d_dst = seq_embeds[0].size(-1)
        batch_embeds = torch.zeros((bs, max_len, d_dst), dtype=model_dtype, device=device)
        batch_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        batch_labels = torch.full((bs, max_len), -100, dtype=torch.long, device=device)

        for i, (emb, lbl) in enumerate(zip(seq_embeds, seq_labels)):
            L = emb.size(0)
            batch_embeds[i, :L] = emb
            batch_mask[i, :L] = 1
            batch_labels[i, :L] = torch.tensor(lbl, dtype=torch.long, device=device)

        outputs = model(inputs_embeds=batch_embeds, attention_mask=batch_mask, use_cache=False)
        logits = outputs.logits

    else:
        # Variant B: Deep Soft-KV Injection (decoded is kv_list)
        m = interface.num_slots
        seq_ids_list: List[List[int]] = []
        seq_labels_list: List[List[int]] = []
        for item in items:
            prompt_text = format_chat_prompt(
                tokenizer,
                build_receiver_prompt(task, None, item["receiver_question"]),
                receiver_name,
            )
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            target_ids = tokenizer.encode(get_target_text(task, item, eos_tok), add_special_tokens=False)
            seq_ids_list.append(prompt_ids + target_ids)
            seq_labels_list.append([-100] * len(prompt_ids) + target_ids)

        max_len = max(len(s) for s in seq_ids_list)
        batch_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
        text_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
        batch_labels = torch.full((bs, max_len), -100, dtype=torch.long, device=device)
        for i, (ids, lbl) in enumerate(zip(seq_ids_list, seq_labels_list)):
            L = len(ids)
            batch_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            text_mask[i, :L] = 1
            batch_labels[i, :L] = torch.tensor(lbl, dtype=torch.long, device=device)

        full_mask = torch.cat([torch.ones((bs, m), dtype=torch.long, device=device), text_mask], dim=1)
        pos_ids = torch.arange(m, m + max_len, device=device).unsqueeze(0).expand(bs, -1)
        cache_pos = torch.arange(m, m + max_len, device=device)

        outputs = model(
            input_ids=batch_ids,
            attention_mask=full_mask,
            position_ids=pos_ids,
            past_key_values=kv_list_to_dynamic_cache(decoded),
            cache_position=cache_pos,
            use_cache=False,
        )
        logits = outputs.logits

    # Per-item mean CE strictly on target tokens (avoids full [B, T, V] fp32 allocation)
    shift_labels = batch_labels[:, 1:]
    per_item_losses: List[torch.Tensor] = []
    for i in range(bs):
        valid = shift_labels[i] != -100
        if valid.any():
            item_logits = logits[i, :-1, :][valid].float()
            item_targets = shift_labels[i][valid]
            per_item_losses.append(F.cross_entropy(item_logits, item_targets, reduction="mean"))
        else:
            per_item_losses.append(torch.zeros((), dtype=torch.float32, device=device))

    return torch.stack(per_item_losses), norm_ratio


@torch.no_grad()
def evaluate_val_loss(
    model: Any,
    tokenizer: Any,
    receiver_name: str,
    task: str,
    interface: CommunicationInterface,
    val_loader: DataLoader,
    model_dtype: torch.dtype,
    max_batches: int = 50,
) -> Tuple[float, float]:
    interface.eval()
    losses: List[float] = []
    ratios: List[float] = []
    for b_idx, (h_pad, h_mask, items) in enumerate(val_loader):
        if b_idx >= max_batches:
            break
        h_pad = h_pad.to("cuda", non_blocking=True)
        h_mask = h_mask.to("cuda", non_blocking=True)
        z, _, _ = interface.encode(h_pad, h_mask)
        ce_per_item, ratio = forward_receiver_loss(
            model, tokenizer, receiver_name, task, interface, z, items, model_dtype
        )
        losses.append(float(ce_per_item.mean().item()))
        ratios.append(ratio)
    interface.train()
    return float(sum(losses) / max(len(losses), 1)), float(sum(ratios) / max(len(ratios), 1))


def ensure_cached_splits(
    sender_name: str,
    task: str,
    layer: str,
    profile: HardwareProfile,
    smoke: bool,
    existing_model: Any = None,
    existing_tokenizer: Any = None,
) -> Tuple[Path, Path]:
    """Ensure train and val sender hidden states are cached locally (or restored from Drive)."""
    paths = get_paths()
    split_files = get_split_files(paths["data_dir"], task, smoke=smoke)
    prefix = f"{task}_smoke" if smoke else task
    train_key = f"{prefix}_train"
    val_key = f"{prefix}_val"

    out_paths: Dict[str, Path] = {}
    for key in (train_key, val_key):
        local_p, drive_p = get_hidden_cache_paths(sender_name, key, layer)
        if local_p.exists() or drive_p.exists():
            res = cache_sender_hidden_states(
                sender_name, key, read_jsonl(split_files[key]), [layer], profile
            )
            out_paths[key] = res[layer]
        else:
            res = cache_sender_hidden_states(
                sender_name,
                key,
                read_jsonl(split_files[key]),
                [layer],
                profile,
                model=existing_model,
                tokenizer=existing_tokenizer,
            )
            out_paths[key] = res[layer]
    return out_paths[train_key], out_paths[val_key]


def train_interface(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    paths = get_paths()

    if args.smoke:
        args.sender = "Qwen/Qwen3-0.6B"
        args.receiver = "Qwen/Qwen3-0.6B"

    profile = detect_hardware(args.receiver)
    is_homogeneous = args.sender == args.receiver

    # Ensure sender hidden states exist BEFORE loading receiver (strict one-model rule for E2)
    if not is_homogeneous:
        train_cache_p, val_cache_p = ensure_cached_splits(
            args.sender, args.task, args.layer, profile, smoke=args.smoke
        )

    # Load ONE frozen receiver LLM.
    # Note: gradient checkpointing works cleanly for Variant A (inputs_embeds requires grad, use_cache=False),
    # but is disabled for Variant B because torch.utils.checkpoint cannot trace gradients through DynamicCache objects.
    model, tokenizer, profile, recv_cfg = load_frozen_backbone(
        args.receiver,
        profile,
        force_fp32=args.force_fp32,
        enable_grad_checkpointing=(args.decoder.upper() == "A"),
    )

    if is_homogeneous:
        train_cache_p, val_cache_p = ensure_cached_splits(
            args.sender,
            args.task,
            args.layer,
            profile,
            smoke=args.smoke,
            existing_model=model,
            existing_tokenizer=tokenizer,
        )

    # Mandatory Variant B equivalence test during --smoke
    if args.smoke and (args.decoder.upper() == "B" or args.verify_variant_b):
        verify_variant_b_equivalence(model, tokenizer, recv_cfg, num_slots=args.M)

    embed_mean_norm, kv_mean_norm = estimate_receiver_norms(model, tokenizer)
    print(f"[Norms] Receiver embed_mean_norm={embed_mean_norm:.4f} | kv_mean_norm={kv_mean_norm:.4f}")

    # Optional diagnostic: lightweight Receiver LoRA (tests frozen-receiver vs adapted-receiver)
    lora_params: List[torch.nn.Parameter] = []
    if args.receiver_lora_r > 0:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.receiver_lora_r,
            lora_alpha=2 * args.receiver_lora_r,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        lora_params = [p for p in model.parameters() if p.requires_grad]
        print(f"[Diagnostic LoRA] Attached receiver LoRA r={args.receiver_lora_r}: {sum(p.numel() for p in lora_params) / 1e6:.2f}M trainable params")

    # Load packed FP16 hidden states directly into 50 GB CPU RAM
    split_files = get_split_files(paths["data_dir"], args.task, smoke=args.smoke)
    prefix = f"{args.task}_smoke" if args.smoke else args.task
    train_rows = read_jsonl(split_files[f"{prefix}_train"])
    val_rows = read_jsonl(split_files[f"{prefix}_val"])
    train_ds_full = CachedHiddenStateDataset(train_rows, train_cache_p)
    val_ds_full = CachedHiddenStateDataset(val_rows, val_cache_p)
    d_src = train_ds_full.hidden_size

    if args.task == "t1" and args.filter_t1_n is not None:
        tr_idx = [i for i, r in enumerate(train_rows) if int(r["N"]) == args.filter_t1_n]
        va_idx = [i for i, r in enumerate(val_rows) if int(r["N"]) == args.filter_t1_n]
        train_ds: Any = Subset(train_ds_full, tr_idx)
        val_ds: Any = Subset(val_ds_full, va_idx)
        print(f"[Filter] Restricted T1 to N={args.filter_t1_n}: train={len(tr_idx)}, val={len(va_idx)}")
    else:
        train_ds = train_ds_full
        val_ds = val_ds_full

    # Effective batch size locked at 16
    micro_bs = profile.micro_batch_size
    grad_accum = profile.grad_accum_steps
    assert micro_bs * grad_accum == EFFECTIVE_BATCH_SIZE

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_bs,
        shuffle=True,
        collate_fn=collate_hidden_states,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=micro_bs,
        shuffle=False,
        collate_fn=collate_hidden_states,
        pin_memory=True,
    )

    interface = CommunicationInterface(
        d_src=d_src,
        receiver_cfg=recv_cfg,
        num_slots=args.M,
        d_c=args.d_c,
        decoder_variant=args.decoder,
        quantizer_type=args.quantizer,
        embed_mean_norm=embed_mean_norm,
        kv_mean_norm=kv_mean_norm,
        kv_stride=args.kv_stride,
        zero_init_gate=args.zero_init_gate,
    ).to("cuda", dtype=torch.float32)

    all_trainable_params = list(interface.parameters()) + lora_params
    n_params = sum(p.numel() for p in interface.parameters() if p.requires_grad)
    print(
        f"[Interface] Trainable FP32 params: {n_params / 1e6:.2f}M | decoder={args.decoder} "
        f"(zgate={args.zero_init_gate}) | M={args.M} | layer={args.layer} | recv_lora_r={args.receiver_lora_r}"
    )

    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = 20 if args.smoke else (steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.03 * total_steps))

    optimizer = torch.optim.AdamW(all_trainable_params, lr=args.lr, weight_decay=0.01)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=profile.use_grad_scaler)

    run_name = build_run_name(
        args.task, args.sender, args.receiver, args.quantizer,
        args.M, args.layer, args.decoder, args.sep_loss_weight, args.seed, args.smoke,
        filter_t1_n=args.filter_t1_n,
        zero_init_gate=args.zero_init_gate,
        receiver_lora_r=args.receiver_lora_r,
    )
    run_dir = paths["checkpoints_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_p = run_dir / "latest.pt"
    best_ckpt_p = run_dir / "best.pt"

    run_meta = {
        "run_name": run_name,
        "task": args.task,
        "filter_t1_n": args.filter_t1_n,
        "sender": args.sender,
        "receiver": args.receiver,
        "quantizer": args.quantizer,
        "M": args.M,
        "d_c": args.d_c,
        "layer": args.layer,
        "decoder": args.decoder.upper(),
        "kv_stride": args.kv_stride,
        "zero_init_gate": args.zero_init_gate,
        "receiver_lora_r": args.receiver_lora_r,
        "sep_loss_weight": args.sep_loss_weight,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "smoke": args.smoke,
        "d_src": d_src,
        "receiver_cfg": recv_cfg,
        "embed_mean_norm": embed_mean_norm,
        "kv_mean_norm": kv_mean_norm,
        "config_hash": compute_config_hash(vars(args)),
    }

    global_step = 0
    start_epoch = 0
    best_val_loss = float("inf")

    if latest_ckpt_p.exists() and not args.force_restart:
        ckpt = load_checkpoint(latest_ckpt_p, restore_rng=True)
        if ckpt is not None:
            interface.load_state_dict(ckpt["interface_state_dict"])
            if args.receiver_lora_r > 0 and "lora_state_dict" in ckpt:
                model.load_state_dict(ckpt["lora_state_dict"], strict=False)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            global_step = int(ckpt["global_step"])
            start_epoch = int(ckpt["epoch"])
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            print(
                f"[Resume] Loaded {latest_ckpt_p} at step={global_step}/{total_steps}, "
                f"epoch={start_epoch}, best_val={best_val_loss:.4f} (now on {profile.gpu_tier} micro_bs={micro_bs}x{grad_accum})"
            )

    if global_step >= total_steps:
        print(f"[Done] Run {run_name} already completed ({global_step}/{total_steps} steps).")
        unload_backbone(model)
        return best_ckpt_p if best_ckpt_p.exists() else latest_ckpt_p

    checkpointer = TimeBasedCheckpointer(latest_ckpt_p, save_interval_minutes=12.0, eta_interval_minutes=5.0)
    t_train_start = time.time()
    steps_run_this_session = 0

    interface.train()
    optimizer.zero_grad()

    for epoch in range(start_epoch, args.epochs if not args.smoke else 10):
        accum_count = 0
        running_loss = 0.0
        running_sep = 0.0
        running_ratio = 0.0

        for h_pad, h_mask, items in train_loader:
            if global_step >= total_steps:
                break

            h_pad = h_pad.to("cuda", non_blocking=True)
            h_mask = h_mask.to("cuda", non_blocking=True)

            z, aux_loss, _ = interface.encode(h_pad, h_mask)
            ce_true, norm_ratio = forward_receiver_loss(
                model, tokenizer, args.receiver, args.task, interface, z, items, profile.model_dtype
            )
            loss = ce_true.mean() + aux_loss

            sep_val = 0.0
            if args.sep_loss_weight > 0.0 and z.size(0) > 1:
                with torch.no_grad():
                    z_wrong = torch.roll(z, shifts=1, dims=0)
                    ce_wrong, _ = forward_receiver_loss(
                        model, tokenizer, args.receiver, args.task, interface, z_wrong, items, profile.model_dtype
                    )
                l_sep = compute_separation_loss(ce_true, ce_wrong, margin=args.sep_margin)
                loss = loss + args.sep_loss_weight * l_sep
                sep_val = float(l_sep.item())

            scaled_loss = loss / float(grad_accum)
            scaler.scale(scaled_loss).backward()

            running_loss += float(ce_true.mean().item())
            running_sep += sep_val
            running_ratio += norm_ratio
            accum_count += 1

            if accum_count == grad_accum:
                scaler.unscale_(optimizer)
                if args.smoke and global_step == 0:
                    enc_gnorm = sum(p.grad.float().norm().item() for p in interface.encoder.parameters() if p.grad is not None)
                    dec_gnorm = sum(p.grad.float().norm().item() for p in interface.decoder.parameters() if p.grad is not None)
                    print(f"[Smoke Grad Check] encoder_grad_norm={enc_gnorm:.4f} | decoder_grad_norm={dec_gnorm:.4f}")
                    assert enc_gnorm > 0.0 and dec_gnorm > 0.0, "Zero gradients detected in encoder/decoder!"
                torch.nn.utils.clip_grad_norm_(all_trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

                global_step += 1
                steps_run_this_session += 1
                avg_ce = running_loss / grad_accum
                avg_sep = running_sep / grad_accum
                avg_ratio = running_ratio / grad_accum
                running_loss = 0.0
                running_sep = 0.0
                running_ratio = 0.0
                accum_count = 0

                if global_step % (5 if args.smoke else 25) == 0 or global_step == total_steps:
                    sec_per_step = (time.time() - t_train_start) / max(steps_run_this_session, 1)
                    print(
                        f"[Train] step {global_step}/{total_steps} | ep={epoch} | "
                        f"ce={avg_ce:.4f} | sep={avg_sep:.4f} | norm_ratio={avg_ratio:.3f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {sec_per_step:.2f}s/step"
                    )

                checkpointer.maybe_log_eta(
                    global_step, total_steps, extra=f"ce={avg_ce:.4f} norm_ratio={avg_ratio:.3f}"
                )

                if checkpointer.should_save():
                    periodic_payload: Dict[str, Any] = {
                        "meta": run_meta,
                        "interface_state_dict": interface.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "global_step": global_step,
                        "epoch": epoch,
                        "best_val_loss": best_val_loss,
                    }
                    if args.receiver_lora_r > 0:
                        periodic_payload["lora_state_dict"] = {
                            k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k
                        }
                    save_checkpoint(latest_ckpt_p, periodic_payload)
                    checkpointer.mark_saved()
                    print(f"[Checkpoint] Periodic Drive save -> {latest_ckpt_p}")

        # End-of-epoch validation + checkpoint
        val_loss, val_ratio = evaluate_val_loss(
            model, tokenizer, args.receiver, args.task, interface, val_loader, profile.model_dtype
        )
        print(f"[Val] epoch={epoch} step={global_step} | val_ce={val_loss:.4f} | norm_ratio={val_ratio:.3f}")

        ckpt_payload = {
            "meta": run_meta,
            "interface_state_dict": interface.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "global_step": global_step,
            "epoch": epoch + 1,
            "best_val_loss": min(best_val_loss, val_loss),
            "last_val_loss": val_loss,
            "val_norm_ratio": val_ratio,
            "gpu_tier": profile.gpu_tier,
            "model_dtype": profile.model_dtype_str,
            "sec_per_step": round((time.time() - t_train_start) / max(steps_run_this_session, 1), 3),
        }
        if args.receiver_lora_r > 0:
            ckpt_payload["lora_state_dict"] = {
                k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k
            }
        save_checkpoint(latest_ckpt_p, ckpt_payload)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(best_ckpt_p, ckpt_payload)
            print(f"[Checkpoint] New best val_ce={best_val_loss:.4f} -> {best_ckpt_p}")

        if global_step >= total_steps:
            break

    total_wall = time.time() - t_train_start
    print(
        f"[Finished] {run_name} | steps={global_step} | best_val={best_val_loss:.4f} | "
        f"wall={total_wall / 60.0:.2f}m | {total_wall / max(steps_run_this_session, 1):.2f}s/step"
    )
    unload_backbone(model)
    return best_ckpt_p if best_ckpt_p.exists() else latest_ckpt_p


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Latent Comm interface (resumable across GPU tiers).")
    parser.add_argument("--task", type=str, required=True, choices=["t1", "t2"])
    parser.add_argument("--sender", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--receiver", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--quantizer", type=str, default="none", choices=["none", "fsq", "rvq"])
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--d-c", type=int, default=512)
    parser.add_argument("--layer", type=str, default="last")
    parser.add_argument("--decoder", type=str, default="A", choices=["A", "B"])
    parser.add_argument("--kv-stride", type=int, default=1)
    parser.add_argument("--zero-init-gate", action="store_true", help="Zero-gate Variant B V projection (LLaMA-Adapter style).")
    parser.add_argument("--receiver-lora-r", type=int, default=0, help="Diagnostic: attach r>0 LoRA to receiver attention.")
    parser.add_argument("--filter-t1-n", type=int, default=None, choices=[4, 8, 16], help="Diagnostic: restrict T1 train/val to a single N.")
    parser.add_argument("--sep-loss-weight", type=float, default=0.0)
    parser.add_argument("--sep-margin", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-fp32", action="store_true")
    parser.add_argument("--force-restart", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--verify-variant-b", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train_interface(parse_args())
