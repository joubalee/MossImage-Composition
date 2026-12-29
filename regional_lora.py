"""MOSS image-token LoRA deltas, adapted from Generation3dX (MIT).
See LICENSE-regional-lora for attribution and license.
"""
from copy import copy
from .composition import active_regions, active_adapters
import logging

import torch

import comfy.lora
import comfy.lora_convert
import comfy.model_base
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter
import folder_paths
WRAPPER_KEY = "moss_composition_regional_lora"
# adapters with a purely additive forward delta h(x); OFT/BOFT transform the output instead
# Core stores DoRA magnitude at a different tuple position for each adapter.
ADDITIVE_ADAPTER_DORA_SLOTS = (
    (comfy.weight_adapter.LoRAAdapter, 4),
    (comfy.weight_adapter.LoHaAdapter, 7),
    (comfy.weight_adapter.LoKrAdapter, 8),
)


def box_token_mask(bbox, rows, cols, h, w, feather, device):
    # bbox is Create Bounding Boxes' [y0, x0, y1, x1] on a 0-1000 scale of the h x w token extent; the grid of
    # rows x cols tokens can be larger when the model pads the latent up to whole patches
    y0, x0, y1, x1 = (v / 1000 for v in bbox)

    def ramp(n, extent, a, b):
        # smoothstep that only feathers inward: 0 at and outside the edge, so the LoRA never reaches past its box.
        # An edge on the canvas border has no neighbour to fade towards; it covers the padded tokens past it too.
        width = max(1e-3, min(feather * extent, 0.5 * (b - a) * extent))
        t = torch.arange(n, device=device, dtype=torch.float32) + 0.5
        lo = -n if a <= 0 else a * extent
        hi = 2 * n if b >= 1 else b * extent
        if feather == 0:
            return ((t >= lo) & (t < hi)).float()
        t = (torch.minimum(t - lo, hi - t) / width).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    return (ramp(rows, h, y0, y1)[:, None] * ramp(cols, w, x0, x1)[None, :]).flatten()


def token_selections(masks):
    """Keep feather weights and overlap ownership, but skip zero-weight tokens.

    The gather/scatter overhead can outweigh the savings for large boxes. Keep
    the original dense path for those, and use compact GEMMs for smaller boxes.
    """
    selections = []
    for mask in masks:
        indices = torch.where(mask.reshape(-1) != 0)[0]
        if indices.numel() * 2 <= mask.shape[-2]:
            selections.append((indices, mask.index_select(-2, indices)))
        else:
            selections.append((None, mask))
    return selections


def make_hook(entries, masks, start, selections=None):
    length = masks[0].shape[-2]
    if selections is None:
        selections = token_selections(masks)

    def hook(module, args, out):
        # Only image tokens are eligible. For compact regions, skip the zero
        # entries before the adapter matmuls, not just after them.
        x = args[0].narrow(-2, start, length)
        span = out.narrow(-2, start, length)
        selected_inputs = {}
        for region, adapter, part in entries:
            indices, weights = selections[region]
            target = span if part is None else span.narrow(-1, part[0], part[1])
            if indices is None:
                target.add_(adapter.h(x, span) * weights)
            else:
                if not indices.numel():
                    continue
                if region not in selected_inputs:
                    selected_inputs[region] = x.index_select(-2, indices)
                selected_span = span.index_select(-2, indices)
                delta = adapter.h(selected_inputs[region], selected_span) * weights
                selected_target = selected_span if part is None else selected_span.narrow(-1, part[0], part[1])
                selected_target.add_(delta)
                # Unique indices; copy the updated rows back. This also preserves
                # dense add_'s mixed-dtype arithmetic without scatter atomics.
                target.index_copy_(-2, indices, selected_target)
    return hook


class RegionalLoRAWrapper:
    def __init__(self, boxes, strengths, targets, feather, device, dtype):
        self.boxes = boxes
        self.strengths = strengths
        self.targets = targets  # {module name: [(region, adapter, (offset, size) or None)]}
        self.feather = feather
        self.device = device
        self.dtype = dtype
        self._mask_key = None
        self._mask_plan = None

    def outer_sample(self, executor, *args, **kwargs):
        # LoRA weights live on the GPU only for one sampling call. Moving them before the sampler loads the model lets
        # the model loader see the memory as used, and dropping them afterwards frees it for the VAE decode.
        adapters = [adapter for entries in self.targets.values() for _, adapter, _ in entries]
        stored = [adapter.weights for adapter in adapters]
        try:
            for adapter in adapters:
                adapter.weights = tuple(w.to(device=self.device, dtype=self.dtype) if torch.is_tensor(w) else w for w in adapter.weights)
            return executor(*args, **kwargs)
        finally:
            for adapter, weights in zip(adapters, stored):
                adapter.weights = weights

    def masks(self, height, width, text_len, device, dtype):
        """Returns the first masked sequence position and one mask per region over the masked span."""
        masks = torch.stack([box_token_mask(box, height, width, height, width, self.feather, device) for box in self.boxes])
        scores = torch.stack([m * abs(s) for m, s in zip(masks, self.strengths)])
        # Canvas draws the last box on top. Give that box priority on equal scores.
        winner = len(masks) - 1 - scores.flip([0]).argmax(dim=0)
        masks = masks * (winner == torch.arange(len(masks), device=device)[:, None])
        return 0, masks.to(dtype).unsqueeze(-1).unsqueeze(1).unbind(0)

    def __call__(self, executor, x, timestep, context, *args, **kwargs):
        key = (x.shape[-2], x.shape[-1], x.device, x.dtype)
        if self._mask_key != key:
            start, masks = self.masks(*key[:2], context.shape[1], x.device, x.dtype)
            self._mask_plan = (start, masks, token_selections(masks))
            self._mask_key = key
        start, masks, selections = self._mask_plan
        dm = executor.class_obj
        handles = []
        forced = []
        try:
            for name, entries in self.targets.items():
                entries = [entry for entry in entries
                           if selections[entry[0]][0] is None or selections[entry[0]][0].numel()]
                if not entries:
                    continue
                module = dm.get_submodule(name)
                handles.append(module.register_forward_hook(make_hook(entries, masks, start, selections)))
                # linear_input_act fuses the input activation into quantized GEMMs without calling the module (MOSS ffn_down on int8)
                forced.append((module, module.comfy_force_forward))
                module.comfy_force_forward = True
            return executor(x, timestep, context, *args, **kwargs)
        finally:
            for h in handles:
                h.remove()
            for module, value in forced:
                module.comfy_force_forward = value


def load_region_lora(model, key_map, lora_name, strength, region, targets, blocks):
    lora = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", lora_name), safe_load=True)
    patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), key_map)
    collect_region_patches(model, patches, lora_name, strength, region, targets, blocks)


def collect_region_patches(model, patches, lora_name, strength, region, targets, blocks):
    matched = 0
    outside = 0
    skipped = []
    for target, patch in patches.items():
        dora_slot = next((slot for adapter, slot in ADDITIVE_ADAPTER_DORA_SLOTS if isinstance(patch, adapter)), None)
        if dora_slot is None:
            skipped.append(target)
            continue
        # Core's additive forward paths do not apply the DoRA magnitude.
        if patch.weights[dora_slot] is not None:
            raise ValueError(
                f"Regional LoRA: '{lora_name}' uses DoRA. Per-box LoRA does not support DoRA. "
                "Choose a regular LoRA for this box."
            )
        weight_key, part = (target[0], target[1]) if isinstance(target, tuple) else (target, None)
        if part is not None:
            dim, offset, size = part[:3]
            if dim != 0:
                skipped.append(target)
                continue
            part = (offset, size)
        name = weight_key[len("diffusion_model."):-len(".weight")]
        if not name.startswith(blocks):
            outside += 1
            continue
        model.model.diffusion_model.get_submodule(name)
        patch = copy(patch)  # The Core loader may feed other model branches.
        patch.multiplier = strength
        targets.setdefault(name, []).append((region, patch, part))
        matched += 1
    logging.info("Regional LoRA: region %d '%s' matched %d modules", region, lora_name, matched)
    if outside:
        logging.info("Regional LoRA: '%s' has %d layers outside the image blocks (text-only or global), not applied", lora_name, outside)
    if skipped:
        logging.warning("Regional LoRA: '%s' has %d patches that cannot be applied regionally and are ignored: %s", lora_name, len(skipped), skipped[:5])
    if matched == 0:
        raise ValueError("Regional LoRA: '{}' matched no layers of this {} model.".format(lora_name, type(model.model).__name__))



def apply_loras(model, state):
    """One mask per region; all enabled LoRAs in that region share the mask."""
    boxes, strengths, targets = [], [], {}
    key_map = None
    for region in active_regions(state):
        entries = active_adapters(region, "loras")
        if not entries:
            continue
        if key_map is None:
            if not isinstance(model.model, comfy.model_base.MOSSImage):
                raise ValueError("Regional LoRAs require a MOSS-Image/Kromoss model.")
            key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        for entry in entries:
            try:
                load_region_lora(model, key_map, entry["file"], entry["strength"],
                                 len(boxes), targets, "layers.")
            except Exception as exc:
                raise ValueError(f"{region['name']}: LoRA {entry['file']}: {exc}") from exc
        x0, y0, x1, y1 = region["box"]
        boxes.append([v * 1000 for v in (y0, x0, y1, x1)])
        strengths.append(max(abs(a["strength"]) for a in entries))
    if not boxes:
        return model
    wrapped = model.clone()
    hook = RegionalLoRAWrapper(boxes, strengths, targets, state["settings"]["feather"],
                               model.load_device, model.model.get_dtype_inference())
    wrappers = comfy.patcher_extension.WrappersMP
    for kind in (wrappers.OUTER_SAMPLE, wrappers.DIFFUSION_MODEL):
        wrapped.remove_wrappers_with_key(kind, WRAPPER_KEY)
    wrapped.add_wrapper_with_key(wrappers.OUTER_SAMPLE, WRAPPER_KEY, hook.outer_sample)
    wrapped.add_wrapper_with_key(wrappers.DIFFUSION_MODEL, WRAPPER_KEY, hook)
    return wrapped
