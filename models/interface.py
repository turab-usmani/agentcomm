"""Communication interface between frozen LLM agents (Research Plan v4, Section 3.3).

Architecture (all trainable weights strictly FP32):
  H [B, T, d_src] -> CrossAttentionEncoder (2 layers, d_c=512, M queries)
                  -> Quantizer ('none' in Stage 1; FSQ/RVQ hooks for Stage 2)
                  -> Decoder Variant A (Soft-Token Injection, norm-matched)
                     OR Variant B (Deep Soft-KV Injection via DynamicCache, GQA-exact)
                  -> Frozen Receiver LLM

Also includes:
- Anti-ignore separation loss (L_sep, Gate 1 Fix #2).
- Mandatory Variant B batched-vs-single generation equivalence check (--smoke).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


# ---------------------------------------------------------------------------
# 1. Cross-Attention Perceiver-Style Encoder (2 Layers, width d_c=512)
# ---------------------------------------------------------------------------

class CrossAttentionBlock(nn.Module):
    """Pre-LN Cross-Attention over sender hidden states + Slot Self-Attention + FFN."""

    def __init__(self, d_c: int = 512, n_heads: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_q_cross = nn.LayerNorm(d_c)
        self.norm_kv_cross = nn.LayerNorm(d_c)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_c, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        self.norm_self = nn.LayerNorm(d_c)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_c, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        self.norm_ffn = nn.LayerNorm(d_c)
        self.ffn = nn.Sequential(
            nn.Linear(d_c, d_c * 4),
            nn.GELU(),
            nn.Linear(d_c * 4, d_c),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_valid_mask: torch.Tensor) -> torch.Tensor:
        # MultiheadAttention key_padding_mask: True means IGNORE (padding)
        key_padding_mask = ~kv_valid_mask.bool()
        q_norm = self.norm_q_cross(q)
        kv_norm = self.norm_kv_cross(kv)
        cross_out, _ = self.cross_attn(
            q_norm, kv_norm, kv_norm, key_padding_mask=key_padding_mask, need_weights=False
        )
        q = q + cross_out

        q_self = self.norm_self(q)
        self_out, _ = self.self_attn(q_self, q_self, q_self, need_weights=False)
        q = q + self_out

        q = q + self.ffn(self.norm_ffn(q))
        return q


class CrossAttentionEncoder(nn.Module):
    """Compresses variable-length sender states H [B, T, d_src] into M slots [B, M, d_c]."""

    def __init__(
        self,
        d_src: int,
        num_slots: int = 16,
        d_c: int = 512,
        num_layers: int = 2,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.d_src = d_src
        self.num_slots = num_slots
        self.d_c = d_c
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_src),
            nn.Linear(d_src, d_c),
        )
        self.queries = nn.Parameter(torch.randn(1, num_slots, d_c) * 0.02)
        self.layers = nn.ModuleList(
            [CrossAttentionBlock(d_c=d_c, n_heads=n_heads) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_c)

    def forward(self, hidden_states: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # Always compute encoder in FP32
        h = self.in_proj(hidden_states.float())
        q = self.queries.expand(h.size(0), -1, -1)
        for layer in self.layers:
            q = layer(q, h, valid_mask)
        return self.out_norm(q)


# ---------------------------------------------------------------------------
# 2. Decoder Variant A: Norm-Matched Soft-Token Injection
# ---------------------------------------------------------------------------

class SoftTokenDecoder(nn.Module):
    """Maps latent slots [B, M, d_c] -> M soft tokens [B, M, d_dst] with norm matching."""

    def __init__(self, d_c: int, d_dst: int, embed_mean_norm: float) -> None:
        super().__init__()
        self.d_dst = d_dst
        self.register_buffer("embed_mean_norm", torch.tensor(float(embed_mean_norm), dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.Linear(d_c, d_dst),
            nn.GELU(),
            nn.Linear(d_dst, d_dst),
        )
        self.norm = nn.LayerNorm(d_dst, elementwise_affine=False)
        # LayerNorm output has RMS = 1 -> L2 norm = sqrt(d_dst).
        # Initializing output_scale = embed_mean_norm / sqrt(d_dst) matches real embedding norm exactly.
        init_scale = float(embed_mean_norm) / math.sqrt(d_dst)
        self.output_scale = nn.Parameter(torch.full((d_dst,), init_scale, dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, float]:
        h = self.norm(self.mlp(z.float()))
        soft_tokens = h * self.output_scale
        with torch.no_grad():
            mean_norm = float(soft_tokens.norm(dim=-1).mean().item())
            ratio = mean_norm / max(float(self.embed_mean_norm.item()), 1e-6)
        return soft_tokens, ratio


# ---------------------------------------------------------------------------
# 3. Decoder Variant B: Deep Soft-KV Injection (GQA-Exact)
# ---------------------------------------------------------------------------

class DeepSoftKVDecoder(nn.Module):
    """Maps latent slots [B, M, d_c] -> prefix K/V across receiver layers.

    Strictly reads num_hidden_layers, num_key_value_heads, and head_dim from config.json.
    """

    def __init__(
        self,
        d_c: int,
        num_hidden_layers: int,
        num_key_value_heads: int,
        head_dim: int,
        kv_stride: int = 1,
        kv_mean_norm: float = 1.0,
        zero_init_gate: bool = False,
    ) -> None:
        super().__init__()
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_kv_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.kv_stride = int(kv_stride)
        self.zero_init_gate = bool(zero_init_gate)
        self.active_layers = list(range(0, self.num_hidden_layers, self.kv_stride))
        self.register_buffer("kv_mean_norm", torch.tensor(float(kv_mean_norm), dtype=torch.float32))

        per_layer_kv_dim = 2 * self.num_kv_heads * self.head_dim
        self.shared_hidden = nn.Sequential(
            nn.Linear(d_c, d_c),
            nn.GELU(),
            nn.LayerNorm(d_c),
        )
        # Single fused projection for all active layers for speed & compactness
        self.kv_proj = nn.Linear(d_c, len(self.active_layers) * per_layer_kv_dim)
        # If zero_init_gate is enabled, start with small K scale (0.1x) and zero-gated V (tanh(0)=0)
        # so step 0 does not corrupt frozen attention across all layers (LLaMA-Adapter style).
        init_scale = (0.1 if self.zero_init_gate else 1.0) * float(kv_mean_norm) / math.sqrt(self.head_dim)
        self.kv_scale = nn.Parameter(
            torch.full((len(self.active_layers), 2, self.num_kv_heads, 1, self.head_dim), init_scale, dtype=torch.float32)
        )
        if self.zero_init_gate:
            # Per-layer value gate initialized at 0.0 (tanh(0)=0); opens smoothly during training
            self.v_gate = nn.Parameter(torch.zeros((len(self.active_layers), 1, 1, 1, 1), dtype=torch.float32))
        else:
            self.v_gate = None

    def forward(
        self, z: torch.Tensor, target_dtype: torch.dtype
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], float]:
        bs, m, _ = z.shape
        h = self.shared_hidden(z.float())
        raw = self.kv_proj(h)  # [B, M, n_active * 2 * H_kv * D]
        raw = raw.view(bs, m, len(self.active_layers), 2, self.num_kv_heads, self.head_dim)
        # Normalize per-head vector to unit RMS then apply learned scale
        rms = raw.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        raw = raw / rms
        # Permute to [n_active, 2, B, H_kv, M, D]
        raw = raw.permute(2, 3, 0, 4, 1, 5)
        scaled = raw * self.kv_scale.unsqueeze(2)
        if self.v_gate is not None:
            gate = torch.tanh(self.v_gate)  # [n_active, 1, 1, 1, 1]
            k_part = scaled[:, 0:1]
            v_part = scaled[:, 1:2] * gate.unsqueeze(1)
            scaled = torch.cat([k_part, v_part], dim=1)

        with torch.no_grad():
            mean_norm = float(scaled.norm(dim=-1).mean().item())
            ratio = mean_norm / max(float(self.kv_mean_norm.item()), 1e-6)

        active_map = {layer_idx: i for i, layer_idx in enumerate(self.active_layers)}
        zero_kv: Optional[torch.Tensor] = None
        kv_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in range(self.num_hidden_layers):
            if layer_idx in active_map:
                idx = active_map[layer_idx]
                k = scaled[idx, 0].to(target_dtype).contiguous()
                v = scaled[idx, 1].to(target_dtype).contiguous()
            else:
                if zero_kv is None:
                    zero_kv = torch.zeros(
                        (bs, self.num_kv_heads, m, self.head_dim),
                        dtype=target_dtype,
                        device=z.device,
                    )
                k, v = zero_kv, zero_kv
            kv_list.append((k, v))
        return kv_list, ratio


def kv_list_to_dynamic_cache(kv_list: List[Tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """Wrap a list of (K, V) layer tuples into a fresh HF DynamicCache."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_list):
        cache.update(k, v, layer_idx)
    return cache


# ---------------------------------------------------------------------------
# 4. Unified Communication Interface
# ---------------------------------------------------------------------------

class CommunicationInterface(nn.Module):
    """End-to-end trainable FP32 interface (Encoder -> Quantizer -> Decoder A/B)."""

    def __init__(
        self,
        d_src: int,
        receiver_cfg: Dict[str, Any],
        num_slots: int = 16,
        d_c: int = 512,
        decoder_variant: str = "A",
        quantizer_type: str = "none",
        embed_mean_norm: float = 1.0,
        kv_mean_norm: float = 1.0,
        kv_stride: int = 1,
        zero_init_gate: bool = False,
    ) -> None:
        super().__init__()
        self.d_src = int(d_src)
        self.num_slots = int(num_slots)
        self.d_c = int(d_c)
        self.decoder_variant = decoder_variant.upper()
        self.quantizer_type = quantizer_type.lower()

        self.encoder = CrossAttentionEncoder(d_src=d_src, num_slots=num_slots, d_c=d_c)

        # Quantizer hook (Stage 1 uses 'none'; Stage 2 plugs FSQ/RVQ here)
        if self.quantizer_type != "none":
            raise NotImplementedError(
                f"Quantizer '{self.quantizer_type}' will be enabled in Stage 2."
            )

        if self.decoder_variant == "A":
            self.decoder = SoftTokenDecoder(
                d_c=d_c,
                d_dst=int(receiver_cfg["hidden_size"]),
                embed_mean_norm=embed_mean_norm,
            )
        elif self.decoder_variant == "B":
            self.decoder = DeepSoftKVDecoder(
                d_c=d_c,
                num_hidden_layers=int(receiver_cfg["num_hidden_layers"]),
                num_key_value_heads=int(receiver_cfg["num_key_value_heads"]),
                head_dim=int(receiver_cfg["head_dim"]),
                kv_stride=kv_stride,
                kv_mean_norm=kv_mean_norm,
                zero_init_gate=zero_init_gate,
            )
        else:
            raise ValueError(f"Unknown decoder_variant: {decoder_variant}")

    def encode(self, hidden_states: torch.Tensor, valid_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode sender states -> (z_quantized, aux_loss, codes_or_None)."""
        z = self.encoder(hidden_states, valid_mask)
        aux_loss = torch.zeros((), dtype=torch.float32, device=z.device)
        return z, aux_loss, None

    def decode(
        self, z: torch.Tensor, target_dtype: torch.dtype
    ) -> Tuple[Any, float]:
        """Decode latent z -> (soft_tokens [B, M, d_dst] OR kv_list, norm_ratio)."""
        if self.decoder_variant == "A":
            soft_tokens, ratio = self.decoder(z)
            return soft_tokens.to(target_dtype), ratio
        return self.decoder(z, target_dtype=target_dtype)


# ---------------------------------------------------------------------------
# 5. Helper Diagnostics: Embedding/KV Norm Estimation, L_sep, Variant B Check
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_receiver_norms(model: Any, tokenizer: Any) -> Tuple[float, float]:
    """Estimate receiver input embedding mean L2 norm and typical KV head L2 norm."""
    embed_w = model.get_input_embeddings().weight.detach().float()
    embed_mean_norm = float(embed_w.norm(dim=-1).mean().item())

    sample = tokenizer("Entity: Alice; color: red; city: Tokyo; code: 1042.", return_tensors="pt").to("cuda")
    out = model(**sample, use_cache=True)
    pkv = out.past_key_values
    kv_norms = []
    if hasattr(pkv, "layers") and len(pkv.layers) > 0:
        # transformers 5.x DynamicCache
        for layer in pkv.layers:
            if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
                kv_norms.append(float(layer.keys.float().norm(dim=-1).mean().item()))
                kv_norms.append(float(layer.values.float().norm(dim=-1).mean().item()))
    elif hasattr(pkv, "key_cache") and len(pkv.key_cache) > 0:
        # transformers 4.x DynamicCache
        for k, v in zip(pkv.key_cache, pkv.value_cache):
            kv_norms.append(float(k.float().norm(dim=-1).mean().item()))
            kv_norms.append(float(v.float().norm(dim=-1).mean().item()))
    elif isinstance(pkv, (tuple, list)):
        for k, v in pkv:
            kv_norms.append(float(k.float().norm(dim=-1).mean().item()))
            kv_norms.append(float(v.float().norm(dim=-1).mean().item()))
    kv_mean_norm = float(sum(kv_norms) / len(kv_norms)) if kv_norms else 1.0
    del out, pkv
    return embed_mean_norm, kv_mean_norm


def compute_separation_loss(
    ce_true_per_item: torch.Tensor,
    ce_wrong_per_item: torch.Tensor,
    margin: float = 0.5,
) -> torch.Tensor:
    """Anti-ignore contrastive separation loss (Gate 1 Fix #2).

    Encourages ce_true + margin < ce_wrong so the receiver must rely on sample-specific latents.
    """
    return F.relu(ce_true_per_item - ce_wrong_per_item.detach() + margin).mean()


@torch.no_grad()
def verify_variant_b_equivalence(
    model: Any,
    tokenizer: Any,
    receiver_cfg: Dict[str, Any],
    num_slots: int = 8,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Mandatory Stage 1 --smoke check for Variant B (Research Plan v4, Section 0).

    Asserts that single-item generation and left-padded batched generation with prefix
    past_key_values produce:
      (a) first-step logits within max abs diff <= 1e-2
      (b) identical greedy outputs for the first 32 tokens.
    """
    device = next(model.parameters()).device
    orig_dtype = next(model.parameters()).dtype
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    # Run the equivalence assertion in float32 (Qwen3-0.6B is only ~2.4 GB in fp32)
    # so bf16's 7-bit mantissa cuBLAS batching drift (~0.5 even on unpadded items)
    # doesn't mask or falsely fail the strict <= 1e-2 masking/RoPE/cache check.
    cast_to_fp32 = orig_dtype == torch.bfloat16
    if cast_to_fp32:
        model.to(torch.float32)
    dtype = next(model.parameters()).dtype

    prompts = [
        "Question: What is Alice's color?\nRespond with ONLY the single requested value.",
        "Question: Maria bought 4 packs of 12 pencils and gave 9 away. How many pencils does Maria have left?\nSolve step by step and end with '#### <number>'.",
    ]
    bs = len(prompts)
    decoder_b = DeepSoftKVDecoder(
        d_c=128,
        num_hidden_layers=int(receiver_cfg["num_hidden_layers"]),
        num_key_value_heads=int(receiver_cfg["num_key_value_heads"]),
        head_dim=int(receiver_cfg["head_dim"]),
        kv_stride=1,
        kv_mean_norm=1.0,
    ).to(device)
    decoder_b.eval()

    torch.manual_seed(0)
    z = torch.randn(bs, num_slots, 128, device=device, dtype=torch.float32)
    kv_list_batch, _ = decoder_b(z, target_dtype=dtype)

    # 1. Batched left-padded forward + generate
    enc_batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    prompt_len_batch = enc_batch["input_ids"].shape[1]
    prefix_mask_batch = torch.ones((bs, num_slots), dtype=enc_batch["attention_mask"].dtype, device=device)
    full_mask_batch = torch.cat([prefix_mask_batch, enc_batch["attention_mask"]], dim=1)
    # Explicit position_ids: text tokens start at position `num_slots` at the first real token
    pos_batch = (enc_batch["attention_mask"].long().cumsum(-1) - 1).clamp(min=0) + num_slots
    cache_pos_batch = torch.arange(num_slots, num_slots + prompt_len_batch, device=device)

    # Use deterministic math SDPA for the equivalence check so batched (4D-masked)
    # and single-item (unmasked) calls use the exact same kernel — isolates real
    # masking/RoPE/cache bugs from bf16 Flash-vs-Math kernel rounding differences.
    prev_flash = torch.backends.cuda.flash_sdp_enabled() if torch.cuda.is_available() else False
    prev_mem = torch.backends.cuda.mem_efficient_sdp_enabled() if torch.cuda.is_available() else False
    prev_math = torch.backends.cuda.math_sdp_enabled() if torch.cuda.is_available() else True
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)

    try:
        out_batch = model(
            input_ids=enc_batch["input_ids"],
            attention_mask=full_mask_batch,
            position_ids=pos_batch,
            past_key_values=kv_list_to_dynamic_cache(kv_list_batch),
            cache_position=cache_pos_batch,
            use_cache=True,
        )
        first_logits_batch = out_batch.logits[:, -1, :].float()

        # Batched greedy generate (HF transformers 5.x computes cache_position automatically from past_key_values)
        # Note: HF generate() expects attention_mask of shape [B, M + L] when past_key_values has M tokens.
        gen_batch = model.generate(
            input_ids=enc_batch["input_ids"],
            attention_mask=full_mask_batch,
            past_key_values=kv_list_to_dynamic_cache(kv_list_batch),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        texts_batch = tokenizer.batch_decode(gen_batch[:, prompt_len_batch:], skip_special_tokens=True)

        # 2. Single-item forward + generate for each item
        max_logit_diff = 0.0
        per_item_diffs: List[float] = []
        exact_matches = 0
        texts_single: List[str] = []
        for i in range(bs):
            enc_i = tokenizer([prompts[i]], return_tensors="pt", padding=False).to(device)
            len_i = enc_i["input_ids"].shape[1]
            kv_i = [(k[i : i + 1].clone(), v[i : i + 1].clone()) for k, v in kv_list_batch]
            full_mask_i = torch.ones((1, num_slots + len_i), dtype=enc_i["attention_mask"].dtype, device=device)
            pos_i = torch.arange(num_slots, num_slots + len_i, device=device).unsqueeze(0)
            cache_pos_i = torch.arange(num_slots, num_slots + len_i, device=device)

            out_i = model(
                input_ids=enc_i["input_ids"],
                attention_mask=full_mask_i,
                position_ids=pos_i,
                past_key_values=kv_list_to_dynamic_cache(kv_i),
                cache_position=cache_pos_i,
                use_cache=True,
            )
            diff = float((first_logits_batch[i] - out_i.logits[0, -1, :].float()).abs().max().item())
            per_item_diffs.append(round(diff, 6))
            max_logit_diff = max(max_logit_diff, diff)

            gen_i = model.generate(
                input_ids=enc_i["input_ids"],
                attention_mask=full_mask_i,
                past_key_values=kv_list_to_dynamic_cache(kv_i),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            text_i = tokenizer.decode(gen_i[0, len_i:], skip_special_tokens=True)
            texts_single.append(text_i)
            if text_i == texts_batch[i]:
                exact_matches += 1
    finally:
        if cast_to_fp32:
            model.to(orig_dtype)
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(prev_flash)
            torch.backends.cuda.enable_mem_efficient_sdp(prev_mem)
            torch.backends.cuda.enable_math_sdp(prev_math)

    tokenizer.padding_side = orig_pad_side
    del decoder_b
    torch.cuda.empty_cache()

    tol = 1e-2
    passed = (max_logit_diff <= tol) and (exact_matches == bs)
    result = {
        "passed": passed,
        "checked_dtype": str(dtype),
        "orig_dtype": str(orig_dtype),
        "tol": tol,
        "max_first_step_logit_diff": round(max_logit_diff, 6),
        "per_item_diffs": per_item_diffs,
        "greedy_exact_matches": f"{exact_matches}/{bs}",
    }
    print(f"[Variant B Equivalence Test] {result}")
    if not passed:
        for i in range(bs):
            print(f"  [Item {i}] diff={per_item_diffs[i]} | batch={texts_batch[i][:80]!r} | single={texts_single[i][:80]!r}")
    assert passed, f"Variant B batched-vs-single equivalence FAILED: {result}"
    return result
