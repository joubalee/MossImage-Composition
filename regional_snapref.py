"""Global and BBOX SnapRef banks using the vendored Apache-2.0 read runtime."""
import logging
from dataclasses import dataclass

import torch

from .composition import active_regions, active_snapref
from .regional_embeddings import KEY as EMBEDDING_KEY
from .regional_lora import box_token_mask
from .snapref_core import runtime as RT, adapter as AD, compat
from . import snapref_assets as assets

log = logging.getLogger(__name__)
MAX_GROUPS = 8
MAX_REFERENCES = 16


def assignments(state):
    scopes = [(None, state["summary"])] + [(r["box"], r) for r in active_regions(state)]
    return [(box, scope) for box, scope in scopes if active_snapref(scope)]


@dataclass
class ReadSpec:
    key: object
    adapter: object
    pictures: list
    background: str
    strength: float
    fidelity: float
    name: str


def reference_tokens(sizes, cap):
    """Upper bound on retained keys; count each branch separately."""
    return sum(w*h//256 for w,h in (assets.IM.ref_size(*size, cap) for size in sizes))


def fit_reference_cap(sizes, cap, budget):
    """Largest shared cap that fits all reference streams before foreground masking."""
    if not budget or reference_tokens(sizes, cap) <= budget:
        return cap
    if budget < len(sizes):
        raise ValueError(f"SnapRef budget {budget} is below the minimum {len(sizes)} reference tokens")
    low, high = 256, max(256, cap or max(w*h for w,h in sizes))
    while low < high:
        mid = (low+high+1)//2
        if reference_tokens(sizes, mid) <= budget:
            low = mid
        else:
            high = mid-1
    return low


def make_read_specs(model, box, scope):
    s = scope["snapref"]
    entries = [i for i in s["images"] if i["file"] and i["weight"] > 0]
    ad = AD.load(assets.adapter_path(s["adapter"]))
    dm = model.model.diffusion_model
    compat.check_model(dm, RT.model_token(dm))
    compat.check_adapter_fits(ad, dm)
    is_style = assets._style_file(ad.meta)
    mode = s["mode"]
    if mode == "Auto":
        mode = "Style" if is_style else "Character"
    roles = [i["role"] if mode == "Mix" else
             {"Character & Style": "cs", "Character": "char", "Style": "style"}[mode]
             for i in entries]
    pics = []
    for i in entries:
        rgb, alpha = assets.IM.open_picture(assets.image_path(i["file"]))
        pics.append(assets.Picture(rgb, alpha, i["weight"], i["file"]))
    chars = [p for p, role in zip(pics, roles) if role != "style"]
    styles = [p for p, role in zip(pics, roles) if role != "char"]
    char_gain, style_gain = assets._branch_strengths(
        mode, chars, styles, -1, s["character_strength"], s["style_strength"])
    if style_gain and not is_style:
        raise ValueError("Style/Character & Style/Mix style role requires a SnapRef v4 style adapter")
    readers = []
    name = scope.get("name", "Scene")
    key = None if box is None else (scope["id"], tuple(box))
    if char_gain:
        adapter = assets._character_adapter(ad) if is_style else ad
        if s["multi_character"] and len(chars) > 1 and ad.multi is not None:
            adapter = ad.multi
        compat.check_adapter_fits(adapter, dm)
        readers.append(ReadSpec(key, adapter, chars, s["background"],
                                s["strength"] * char_gain * max(p.weight for p in chars), s["fidelity"], name))
    if style_gain:
        readers.append(ReadSpec(key, ad, styles, "keep",
                                s["strength"] * style_gain * max(p.weight for p in styles), s["fidelity"], name))
    return readers


def scoped_masks(scopes, height, width, feather, device):
    """Global reads stack; among overlapping regional groups topmost wins.

    Separate style and character reads of the same scope share a mask.
    """
    unique = list(dict.fromkeys(s for s in scopes if s is not None))
    masks = {}
    if unique:
        owner = torch.full((height * width,), -1, device=device, dtype=torch.long)
        for i, scope in enumerate(unique):
            x0,y0,x1,y1=scope[1]
            coord = [v*1000 for v in (y0,x0,y1,x1)]
            inside = box_token_mask(coord, height, width, height, width, 0, device).bool()
            owner[inside] = i
        for i, scope in enumerate(unique):
            x0,y0,x1,y1=scope[1]
            coord = [v*1000 for v in (y0,x0,y1,x1)]
            masks[scope] = box_token_mask(coord, height, width, height, width, feather, device) * (owner == i)
    masks[None] = torch.ones(height*width, device=device)
    coords = []
    for scope in scopes:
        m = masks[scope]
        idx = torch.where(m > 0)[0]
        coords.append((idx, m[idx]))
    return coords


class ScopedReaders:
    def __init__(self, readers, feather):
        self.readers = readers
        self.feather = feather
        self._coords = {}


    def wrapper(self, executor, x, timestep, context, transformer_options=None, **kwargs):
        to = transformer_options or {}
        if to.get("snapref_moss_run") is not None:
            raise ValueError("Use either integrated Composition SnapRef or the standalone SnapRef Moss node, not both")
        cu = list(to.get("cond_or_uncond") or [0])
        if 0 not in cu and all(reader.uncond_scale <= 0 for _, reader in self.readers):
            return executor(x, timestep, context, transformer_options=to, **kwargs)
        if kwargs.get("ref_kv") is not None or kwargs.get("ref_latents"):
            raise ValueError("Composition SnapRef cannot be combined with native MOSS reference latents")
        dm = executor.class_obj
        RT.install(dm)
        # Cache every independent bank together instead of evicting one every block/step.
        key = ("composition", RT.model_token(dm), str(x.device), x.dtype,
               tuple((r.adapter.token, r.digest, r._weights_uuid()) for _, r in self.readers))
        caches = RT.STORE.get(key)
        if caches is None:
            RT.STORE.clear()
            AD.release_all()
            caches = tuple(r.encode(dm, x.device, x.dtype, to) for _, r in self.readers)
            RT.STORE.put(key, caches)
            RT.STORE.encodes += len(caches)
        # Our embedding wrapper runs inside this one. Include its prefix length
        # now, before rotating reference keys and before regional LoRA hooks.
        payload = kwargs.get(EMBEDDING_KEY)
        text_len = context.shape[1] + (payload[1].shape[0] if payload is not None else 0)
        coord_key = (x.shape[-2], x.shape[-1], x.device)
        if coord_key not in self._coords:
            self._coords = {coord_key: scoped_masks([b for b, _ in self.readers],
                                                 *coord_key[:2], self.feather, x.device)}
        runs = []
        for (_, r), cache, coords in zip(self.readers, caches, self._coords[coord_key]):
            if not cache.total or not coords[0].numel() or (0 not in cu and r.uncond_scale <= 0):
                continue
            cache.rotate_to(float(text_len))
            _, draw, _ = r.adapter.on(x.device, x.dtype)
            run = RT._Run(r._get_ops(), cache, draw, r._lam_on(x.device), r._bias(cache),
                          x.shape[-2]*x.shape[-1], r.uncond_scale)
            runs.append((run, coords))
        options = dict(to)
        if runs:
            options[RT.RUN_KEY] = runs
        return executor(x, timestep, context, transformer_options=options, **kwargs)

    def patch(self, model):
        m = model.clone()
        # Do not permit two independent SnapRef readers on the same graph.
        wrappers = m.wrappers.get(RT.WRAPPER_TYPE, {})
        if wrappers.get("snapref_moss"):
            raise ValueError("Use either integrated Composition SnapRef or the standalone SnapRef Moss node, not both")
        m.remove_wrappers_with_key(RT.WRAPPER_TYPE, RT.WRAPPER_KEY)
        m.add_wrapper_with_key(RT.WRAPPER_TYPE, RT.WRAPPER_KEY, self.wrapper)
        w = m.wrappers[RT.WRAPPER_TYPE]
        m.wrappers[RT.WRAPPER_TYPE] = {RT.WRAPPER_KEY: w.pop(RT.WRAPPER_KEY), **w}
        RT.install(m.model.diffusion_model)
        RT.hook_memory_release()
        return m


def apply_snapref(model, vae, state, stats=None):
    specs = assignments(state)
    if not specs:
        return model
    if vae is None:
        raise ValueError("Connect the MOSS/Flux 2 VAE to the Composition node to use SnapRef")
    if len(specs) > MAX_GROUPS:
        raise ValueError(f"At most {MAX_GROUPS} enabled SnapRef groups per composition")
    if model.wrappers.get(RT.WRAPPER_TYPE, {}).get("snapref_moss"):
        raise ValueError("Disconnect the standalone SnapRef Moss node when using integrated SnapRef")
    if sum(sum(bool(i["file"] and i["weight"] > 0) for i in s["snapref"]["images"])
           for _, s in specs) > MAX_REFERENCES:
        raise ValueError(f"At most {MAX_REFERENCES} active reference images per composition")
    plans = []
    for box, scope in specs:
        try:
            plans.extend(make_read_specs(model, box, scope))
        except Exception as exc:
            raise ValueError(f"{scope.get('name','Scene')} SnapRef: {exc}") from exc
        if len({p.adapter.path for p in plans}) > AD.KEEP_ON_CPU:
            raise ValueError(f"Use at most {AD.KEEP_ON_CPU} different SnapRef adapter files per composition")
    if not plans:
        return model
    settings = state["settings"]
    cap = settings["snapref_max_pixels"]
    budget = settings["snapref_token_budget"]
    sizes = [pic.rgb.size for plan in plans for pic in plan.pictures]
    if budget and settings["snapref_auto_fit"]:
        cap = fit_reference_cap(sizes, cap, budget)
    estimate = reference_tokens(sizes, cap)
    log.info("SnapRef: %d reference streams, up to %d tokens before matting (pixel cap %s, budget %s)",
             len(sizes), estimate, cap or "original", budget or "unlimited")
    readers = []
    dm = model.model.diffusion_model
    keys = 0
    for plan in plans:
        try:
            refs = [assets._prepare(model, vae, dm, p, plan.background, cap) for p in plan.pictures]
        except Exception as exc:
            raise ValueError(f"{plan.name} SnapRef: {exc}") from exc
        keys += sum(r.latent.shape[-2]*r.latent.shape[-1] if r.keep is None else r.keep.numel() for r in refs)
        if budget and keys > budget:
            raise ValueError(f"SnapRef references exceed the configured {budget:,} token budget "
                             f"({keys:,} retained so far). Enable auto-fit or adjust the cap/budget in Advanced.")
        readers.append((plan.key, RT.Reader(plan.adapter, refs, plan.strength,
                                            uncond_scale=1-plan.fidelity, base_model=model.model)))
    log.info("SnapRef: %d retained reference tokens", keys)
    if stats is not None:
        stats.update(tokens=keys, estimate=estimate, budget=budget, cap=cap, streams=len(sizes))
    return ScopedReaders(readers, settings["feather"]).patch(model)
