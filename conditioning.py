"""Integrated text encoding and masked negative guidance."""
from .composition import negative_plan


def encode(clip, text):
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


def negative_masks(plan, width, height):
    """Partition the FLUX.2 latent grid; higher layers own overlapping negatives.

    Masks are never converted to cropped areas, so MOSS rotary coordinates and
    image-token LoRA masks continue to see the whole latent.
    """
    import math
    import torch
    w, h = width // 16, height // 16
    owner = torch.zeros((h, w), dtype=torch.int32)
    for i, region in enumerate(plan["regions"], 1):
        x0, y0, x1, y1 = region["box"]
        a, b = math.floor(round(x0 * w, 9)), math.ceil(round(x1 * w, 9))
        c, d = math.floor(round(y0 * h, 9)), math.ceil(round(y1 * h, 9))
        owner[c:d, a:b] = i
    return [(owner == i).unsqueeze(0).float() for i in range(len(plan["regions"]) + 1)]


def encode_negative(clip, state):
    plan = negative_plan(state)
    if not plan["regions"]:
        return encode(clip, plan["global"])
    masks = negative_masks(plan, state["width"], state["height"])
    prompts = [plan["global"]] + [r["prompt"] for r in plan["regions"]]
    output, merged = [], {}
    for prompt, mask in zip(prompts, masks):
        if not mask.any():
            continue  # fully covered region or no background
        # Identical negative prompts produce the same full-canvas CFG
        # prediction. Their ownership masks are disjoint; union them before
        # sampling instead of asking ComfyUI to predict the same latent twice.
        merged[prompt] = merged[prompt] + mask if prompt in merged else mask
    for prompt, mask in merged.items():
        for tensor, metadata in encode(clip, prompt):
            output.append([tensor, {**metadata, "mask": mask, "mask_strength": 1.0,
                                    "set_area_to_bounds": False}])
    return output
