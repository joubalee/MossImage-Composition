"""Kromoss prefix tokens with spatially restricted MOSS joint attention."""
import math
from functools import partial

from .composition import active_regions, active_adapters

import torch
import comfy.conds
import comfy.model_base
import comfy.patcher_extension
from comfy.ldm.modules.attention import attention_pytorch

from .embedding_store import DIM, MAX_PREFIX_TOKENS, load_prefix, resolve_file

KEY = "moss_composition_regional_embeddings"
# An ordinary text query may not see regional keys in either text or joint blocks.
SHARED = -1


def image_owners(height, width, regions, device):
    """Image queries use the highest-strength containing box, with topmost tie priority."""
    y = (torch.arange(height, device=device) + 0.5) / height
    x = (torch.arange(width, device=device) + 0.5) / width
    owners = torch.full((height, width), SHARED, dtype=torch.long, device=device)
    # Sort ascending so the strongest/later box is written last.
    for region in sorted(range(len(regions)), key=lambda i: (regions[i][2], i)):
        (y0, x0, y1, x1), _, _ = regions[region]
        inside = (y[:, None] >= y0) & (y[:, None] < y1) & (x[None, :] >= x0) & (x[None, :] < x1)
        owners.masked_fill_(inside, region)
    return owners.flatten()


def attention_groups(regions, height, width, text_len, query_len, key_len, device, text_only, global_count=0):
    """Return (query indices, allowed keys) using O(regions * sequence) storage, not N²."""
    prefix_owners = torch.tensor([SHARED] * global_count + [i for i, (_, count, _) in enumerate(regions) for _ in range(count)],
                                 device=device, dtype=torch.long)
    prefix_len = prefix_owners.numel()
    if prefix_len > text_len:
        raise ValueError("Regional embedding prefix length does not match conditioning")
    image_len = 0 if text_only else height * width
    if query_len < image_len + text_len or key_len < query_len:
        raise ValueError("Regional embedding attention sequence does not match MOSS image/text layout")
    if text_only and (query_len != text_len or key_len != text_len):
        raise ValueError("Unexpected MOSS text attention layout")
    owners = image_owners(height, width, regions, device) if not text_only else prefix_owners[:0]
    prefix_start = image_len
    prefix_end = prefix_start + prefix_len
    key_prefix = torch.full((key_len,), SHARED, device=device, dtype=torch.long)
    key_prefix[prefix_start:prefix_end] = prefix_owners
    query_owner = key_prefix[:query_len].clone()
    query_owner[:image_len] = owners
    # Shared normal text, background and reference queries never directly read a regional prefix.
    groups = []
    for region in range(SHARED, len(regions)):
        allowed = (key_prefix == SHARED) | (key_prefix == region)
        indices = torch.where(query_owner == region)[0]
        if not indices.numel():
            continue
        if region != SHARED and image_len:
            # Regional image queries can still see all image keys for scene coherence.
            image_indices = indices[indices < image_len]
            if image_indices.numel():
                groups.append((image_indices, allowed))
            # Prefix queries must not import image features from other regions.
            indices = indices[indices >= image_len]
            allowed = allowed.clone()
            allowed[:image_len] = owners == region
        if indices.numel():
            groups.append((indices, allowed))
    return groups


class RegionalAttention:
    def __init__(self, regions, height, width, text_len, global_count=0):
        self.regions = regions
        self.height, self.width, self.text_len = height, width, text_len
        self.plans = {}
        self.global_count = global_count

    def __call__(self, original, q, k, v, heads, mask=None, **kwargs):
        # MOSS passes flattened [B,N,D] QKV to optimized_attention. Use SDPA:
        # quantized/flash-only kernels may ignore or not support additive masks.
        if kwargs.get("skip_reshape") or kwargs.get("skip_output_reshape") or q.ndim != 3:
            raise ValueError("Unsupported MOSS attention tensor layout")
        options = kwargs.get("transformer_options", {})
        joint = options.get("block_type") == "single"
        text_only = not joint
        plan_key = (text_only, q.shape[1], k.shape[1], q.device)
        if plan_key not in self.plans:
            groups = attention_groups(self.regions, self.height, self.width, self.text_len,
                                      q.shape[1], k.shape[1], q.device, text_only, self.global_count)
            # Compact key indices are computed once, not in each transformer block.
            self.plans[plan_key] = [(indices, allowed, torch.where(allowed)[0])
                                    for indices, allowed in groups]
        if mask is not None:
            if mask.ndim != 4 or mask.shape[-2:] != (1, k.shape[1]):
                raise ValueError("Regional embeddings require MOSS's key-only context attention bias")
            bias = mask.to(device=q.device, dtype=q.dtype)
        result = torch.empty_like(q)
        for indices, allowed, keys in self.plans[plan_key]:
            queries = q if indices.numel() == q.shape[1] else q.index_select(1, indices)
            if mask is None:
                # Removing forbidden keys is mathematically identical to giving
                # them -inf logits. No additive mask is needed; SDPA can use its
                # fast unmasked kernels. Keep all permissible image/text/ref keys.
                if keys.numel() == k.shape[1]:
                    value = attention_pytorch(queries, k, v, heads, **kwargs)
                else:
                    value = attention_pytorch(queries, k.index_select(1, keys),
                                              v.index_select(1, keys), heads, **kwargs)
            else:
                # Non-unit embedding weights (or upstream text biases) still
                # need the original additive logits. Do not quantize or drop them.
                local_bias = bias.masked_fill(~allowed[None, None, None, :], float("-inf"))
                value = attention_pytorch(queries, k, v, heads, mask=local_bias, **kwargs)
            if indices.numel() == q.shape[1]:
                return value
            result.index_copy_(1, indices, value)
        return result


def regional_forward(executor, x, timestep, context, transformer_options=None, *, _cache=None, **kwargs):
    payload = kwargs.pop(KEY, None)
    options = transformer_options or {}
    if payload is None:
        return executor(x, timestep, context, transformer_options=options, **kwargs)
    regions, prefix, biases = payload[:3]
    global_count = payload[3] if len(payload) > 3 else 0
    if any(flag != 0 for flag in options.get("cond_or_uncond", [0])):
        raise ValueError("Connect regional embedding conditioning to the positive sampler input only")
    if options.get("seamless_tiling") or options.get("torus"):
        raise ValueError("Regional embeddings cannot be combined with MOSS seamless tiling")
    if kwargs.get("ref_latents") and kwargs.get("ref_latents_method") not in ("index", "index_timestep_zero"):
        raise ValueError("Regional embeddings require cached or in-sequence reference latents")
    if context.ndim != 3 or context.shape[-1] != DIM or x.ndim != 4:
        raise ValueError("Regional embeddings require MOSS-Image Qwen3.5 conditioning and image latents")

    # Delay prefix insertion until the matching model wrapper runs. Accidentally
    # wiring only the conditioning output can never turn these into global tokens.
    batch, seq, _ = context.shape
    cache = {} if _cache is None else _cache
    prefix_key = (context.device, context.dtype)
    if cache.get("prefix_source") is not prefix or cache.get("prefix_key") != prefix_key:
        cache.update(prefix_source=prefix, prefix_key=prefix_key,
                     prefix=prefix.to(device=context.device, dtype=context.dtype))
    prefix_cond = cache["prefix"][None].expand(batch, -1, -1)
    bias = kwargs.get("context_attention_bias")
    if bias is not None or any(b != 0 for b in biases):
        if bias is None:
            bias = context.new_zeros((batch, seq))
        if bias.ndim != 2 or bias.shape[-1] != seq:
            raise ValueError("Unexpected MOSS conditioning attention bias")
        # Validate on the host rather than synchronizing the GPU on every step.
        limit = torch.finfo(bias.dtype).max
        if any(not math.isfinite(b) or abs(b) > limit for b in biases):
            raise ValueError("Embedding attention bias exceeds the inference dtype")
        prefix_bias = bias.new_tensor(biases)[None].expand(bias.shape[0], -1)
        kwargs["context_attention_bias"] = torch.cat((prefix_bias, bias), dim=1)
    context = torch.cat((prefix_cond, context), dim=1)
    options = options.copy()
    if regions:
        # A model wrapper is reused across denoising steps. Retain only the
        # current geometry's small index plans, never attention activations.
        key = (regions, x.shape[-2], x.shape[-1], context.shape[1], global_count, x.device)
        if cache.get("attention_key") != key:
            cache.update(attention_key=key,
                         attention=RegionalAttention(regions, x.shape[-2], x.shape[-1], context.shape[1], global_count))
        options["optimized_attention_override"] = cache["attention"]
    # The standalone SnapRef reader prepares its keys before prefix insertion.
    # Align both banks to the final text length, if an external reader is active.
    run = options.get("snapref_moss_run")
    if run is not None:
        run.cache.rotate_to(float(context.shape[1]))
        if run.style is not None:
            run.style.cache.rotate_to(float(context.shape[1]))
    return executor(x, timestep, context, transformer_options=options, **kwargs)


def mark_conditioning(positive, prefix, biases, regions, global_count=0):
    out = []
    marker = comfy.conds.CONDConstant((regions, prefix, tuple(biases), global_count) if global_count else (regions, prefix, tuple(biases)))
    for context, original in positive:
        if context.ndim != 3 or context.shape[-1] != DIM:
            raise ValueError(f"Expected MOSS conditioning [B,L,{DIM}]")
        if original.get("area") is not None or original.get("mask") is not None:
            raise ValueError("Use full-canvas positive conditioning with regional embeddings (not cropped/masked conditioning)")
        meta = original.copy()
        model_conds = meta.get("model_conds", {}).copy()
        if KEY in model_conds:
            raise ValueError("Regional embeddings are already applied to this conditioning")
        # Comfy carries model_conds through conversion/extra_conds; the distinct
        # key prevents ordinary negative conditioning from sharing this batch.
        model_conds[KEY] = marker
        meta["model_conds"] = model_conds
        out.append([context, meta])
    return out


def prepend_global(positive, prefix, biases):
    """Global prefixes are ordinary MOSS conditioning, not a model patch."""
    out = []
    for context, original in positive:
        if context.ndim != 3 or context.shape[-1] != DIM:
            raise ValueError(f"Expected MOSS conditioning [B,L,{DIM}]")
        batch, seq, _ = context.shape
        meta = original.copy()
        tokens = prefix.to(device=context.device, dtype=context.dtype)[None].expand(batch, -1, -1)
        existing_mask = meta.get("attention_mask")
        if existing_mask is not None:
            ones = existing_mask.new_ones((existing_mask.shape[0], prefix.shape[0]))
            meta["attention_mask"] = torch.cat((ones, existing_mask), dim=1)
        bias = meta.get("context_attention_bias")
        if bias is not None or any(b != 0 for b in biases):
            if bias is None:
                bias = context.new_zeros((batch, seq), dtype=torch.float32)
            if bias.ndim != 2 or bias.shape[-1] != seq:
                raise ValueError("Unexpected MOSS conditioning attention bias")
            limit = torch.finfo(bias.dtype).max
            if any(not math.isfinite(b) or abs(b) > limit for b in biases):
                raise ValueError("Embedding attention bias exceeds the inference dtype")
            pb = bias.new_tensor(biases)[None].expand(bias.shape[0], -1)
            meta["context_attention_bias"] = torch.cat((pb, bias), dim=1)
        out.append([torch.cat((tokens, context), dim=1), meta])
    return out


def apply_embeddings(model, positive, state):
    """Load all selected prefix tables; group tokens by region, not by file."""
    assignments = [(None, active_adapters(state["summary"], "embeddings"))] + [(r, active_adapters(r, "embeddings")) for r in active_regions(state)]
    assignments = [(r, entries) for r, entries in assignments if entries]
    if not assignments:
        return model, positive
    if not isinstance(model.model, comfy.model_base.MOSSImage):
        raise ValueError("Regional embeddings require a MOSS-Image/Kromoss model")
    vectors, biases, regions = [], [], []
    total, global_count = 0, 0
    for region, entries in assignments:
        count = 0
        for entry in entries:
            try:
                prefix, weights = load_prefix(resolve_file(entry["file"]), entry["concepts"], entry["strength"])
            except Exception as exc:
                raise ValueError(f"{region['name'] if region else 'Scene'}: embedding {entry['file']}: {exc}") from exc
            total += prefix.shape[0]
            count += prefix.shape[0]
            if total > MAX_PREFIX_TOKENS:
                raise ValueError(f"Regional embeddings allow at most {MAX_PREFIX_TOKENS} prefix tokens per canvas")
            vectors.append(prefix)
            biases.extend(weights)
        if region is None:
            global_count = count
        else:
            x0, y0, x1, y1 = region["box"]
            regions.append(((y0, x0, y1, x1), count, max(a["strength"] for a in entries)))
    prefix = torch.cat(vectors)
    if not regions:
        # No regional keys to isolate. Preserve the user's chosen attention
        # backend and let ComfyUI handle native conditioning/batching.
        return model, prepend_global(positive, prefix, biases)
    updated = mark_conditioning(positive, prefix, biases, tuple(regions), global_count)
    wrapped = model.clone()
    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    wrapped.remove_wrappers_with_key(kind, KEY)
    wrapped.add_wrapper_with_key(kind, KEY, partial(regional_forward, _cache={}))
    return wrapped, updated
