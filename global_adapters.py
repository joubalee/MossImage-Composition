"""Scene-wide model LoRAs use ComfyUI's normal weight patching."""
from .composition import active_adapters


def apply_global_loras(model, state):
    entries = active_adapters(state["summary"], "loras")
    if not entries:
        return model
    import comfy.sd
    import comfy.utils
    import folder_paths
    for entry in entries:
        try:
            lora = comfy.utils.load_torch_file(
                folder_paths.get_full_path_or_raise("loras", entry["file"]), safe_load=True)
            model, _ = comfy.sd.load_lora_for_models(model, None, lora, entry["strength"], 0)
        except Exception as exc:
            raise ValueError(f"Scene LoRA {entry['file']}: {exc}") from exc
    return model
