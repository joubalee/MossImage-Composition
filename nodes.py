"""One composition node: model, CLIP, layout, regional adapters, conditioning."""
import hashlib
import os
import uuid

from .composition import active_regions, active_adapters, active_snapref, compile_state, default_state, dump, parse_state
from .conditioning import encode, encode_negative


def reference_preview(images):
    import folder_paths
    from PIL import Image
    if images.ndim != 4 or images.shape[0] < 1 or images.shape[-1] not in (1, 3, 4):
        raise ValueError("Reference must be a nonempty BHWC IMAGE")
    array = images[0].detach().cpu().mul(255).clamp(0, 255).byte().numpy()
    if array.shape[-1] == 1:
        array = array[:, :, 0]
    image = Image.fromarray(array)
    image.thumbnail((2048, 2048))
    filename = "moss_composition_" + uuid.uuid4().hex + ".webp"
    image.save(os.path.join(folder_paths.get_temp_directory(), filename), format="WEBP", quality=88)
    return {"filename": filename, "subfolder": "", "type": "temp"}


class MOSSImageComposition:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "composition": ("STRING", {"default": dump(default_state()), "multiline": True,
                                        "dynamicPrompts": False, "tooltip": "Versioned editor state"}),
        }, "optional": {"reference_image": ("IMAGE", {"tooltip": "Preview underlay only; does not condition the model."}),
                         "vae": ("VAE", {"tooltip": "MOSS/FLUX.2 VAE required only for integrated SnapRef."})}}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "INT", "INT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "width", "height", "prompt")
    FUNCTION = "compose"
    CATEGORY = "conditioning/MOSS"
    DESCRIPTION = ("Create native MOSS layouts, global/regional LoRAs, Kromoss embeddings, SnapRef references, "
                   "and masked CFG negatives. Connect model, positive and negative to your sampler; "
                   "width and height to an Empty Flux 2 Latent Image.")
    HAS_INTERMEDIATE_OUTPUT = True

    @classmethod
    def IS_CHANGED(cls, composition, **kwargs):
        """Invalidate cached adapter results if a selected file or sidecar changes."""
        import folder_paths
        from .embedding_store import resolve_file, file_signature
        files = []
        state = parse_state(composition)
        for region in [state["summary"]] + active_regions(state):
            for a in active_adapters(region, "loras"):
                path = folder_paths.get_full_path("loras", a["file"])
                try:
                    st = os.stat(path) if path else None
                    files.append((path, st.st_mtime_ns, st.st_size) if st else (a["file"], None))
                except OSError:
                    files.append((a["file"], None))
            for a in active_adapters(region, "embeddings"):
                try:
                    files.append(file_signature(resolve_file(a["file"])))
                except (OSError, ValueError):
                    files.append((a["file"], None))
            if active_snapref(region):
                from .snapref_assets import adapter_path, image_path, _background_state
                snap = region["snapref"]
                for item, resolver in [(snap["adapter"], adapter_path)] + [
                        (i["file"], image_path) for i in snap["images"] if i["file"] and i["weight"] > 0]:
                    try:
                        files.append(file_signature(resolver(item)))
                    except (OSError, ValueError, RuntimeError):
                        files.append((item, None))
                files.append(_background_state(snap["background"]))
        return hashlib.sha256(repr(files).encode()).hexdigest()

    def compose(self, model, clip, composition, reference_image=None, vae=None):
        import comfy.model_base
        from .global_adapters import apply_global_loras
        from .regional_lora import apply_loras
        from .regional_embeddings import apply_embeddings
        if not isinstance(model.model, comfy.model_base.MOSSImage):
            raise ValueError("MOSS Image Composition requires a MOSS-Image/Kromoss MODEL.")
        compiled = compile_state(composition)
        state = compiled["state"]
        patched = apply_loras(apply_global_loras(model, state), state)
        positive = encode(clip, compiled["prompt"])
        negative = encode_negative(clip, state)
        patched, positive = apply_embeddings(patched, positive, state)
        snapref_stats = {}
        if any(active_snapref(r) for r in [state["summary"]] + active_regions(state)):
            from .regional_snapref import apply_snapref
            patched = apply_snapref(patched, vae, state, snapref_stats)
        result = (patched, positive, negative, state["width"], state["height"], compiled["prompt"])
        ui = {"moss_composition_warnings": compiled["warnings"]}
        if snapref_stats:
            ui["moss_composition_snapref_stats"] = [snapref_stats]
        if reference_image is not None:
            ui["moss_composition_reference"] = [reference_preview(reference_image)]
        return {"result": result, "ui": ui}
