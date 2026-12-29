# Adapted from ComfyUI-SnapRef-Moss v4.1.0 (Apache-2.0); see LICENSE-snapref.
import hashlib
import logging
from functools import lru_cache
import os
from pathlib import Path
from collections import namedtuple

import numpy as np
import torch

import folder_paths

from .snapref_core import adapter as AD
from .snapref_core import compat
from .snapref_core import imaging as IM
from .snapref_core import matting
from .snapref_core import runtime as RT

FOLDER = "snapref_moss"
MAX_REFERENCES = 4
MAX_CARDS = 8
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif")
NONE = "none"
NO_ADAPTER = "put an adapter in models/snapref_moss"
BACKGROUNDS = ("auto", "remove", "keep")
MODES = ("Auto", "Character", "Style", "Character & Style", "Mix")


def _branch_strengths(mode, chars, styles, style_share, character_strength, style_strength):
    if mode not in ("Character & Style", "Mix"):
        return float(bool(chars)), float(bool(styles))
    # API graphs without the newly appended inputs predate the independent controls.
    if style_share is None:
        style_share = 0.5 if character_strength is None and style_strength is None else -1.0
    share = float(style_share)
    if not -1 <= share <= 1:
        raise ValueError("SnapRef Moss: style_share must be between -1 and 1.")
    if share >= 0:
        return (1 - share, share) if chars and styles else (float(bool(chars)), float(bool(styles)))
    c = 1.0 if character_strength is None else float(character_strength)
    s = 1.0 if style_strength is None else float(style_strength)
    if not (0 <= c <= 2 and 0 <= s <= 2):
        raise ValueError("SnapRef Moss: character and style strengths must be between 0 and 2.")
    return c if chars else 0.0, s if styles else 0.0


log = logging.getLogger("snapref_moss")

Picture = namedtuple("Picture", "rgb alpha weight label")     # PIL RGB, alpha uint8 [H, W] or None, float, str

_ADAPTER_DIR = os.path.join(folder_paths.models_dir, FOLDER)
if FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[FOLDER] = ([_ADAPTER_DIR], {".safetensors"})
matting.search_dirs = [_ADAPTER_DIR, os.path.join(folder_paths.models_dir, "onnx")]

_warned: set = set()


def _background_state(background: str) -> str:
    """Part of a node's IS_CHANGED: whether background removal is available. ComfyUI keeps a node's output while its
    inputs stay the same, so a MODEL made while onnxruntime was missing (every key read) would otherwise be reused
    after onnxruntime was installed."""
    return "|bg:keep" if background == "keep" else f"|bg:{int(bool(matting.status()['ready']))}"


def _warn_once(text: str) -> None:
    if text not in _warned:
        _warned.add(text)
        log.warning("[SnapRef Moss] %s", text)


# ---------------------------------------------------------------------------------------------------------------------
# Files

def adapter_files() -> list:
    """Adapters in models/snapref_moss, then SnapRef Moss files someone put into models/loras ("loras/<name>")."""
    names = sorted(folder_paths.get_filename_list(FOLDER), reverse=True)
    try:
        loras = folder_paths.get_filename_list("loras")
    except Exception:  # noqa: BLE001
        loras = []
    names += ["loras/" + n for n in sorted(loras, reverse=True)
              if "snapref" in os.path.basename(n).lower() and "moss" in os.path.basename(n).lower()]
    return names or [NO_ADAPTER]


def adapter_path(name: str) -> str:
    if not name or name == NO_ADAPTER:
        raise RuntimeError(f"SnapRef Moss: no adapter file. Put the SnapRef Moss .safetensors into {_ADAPTER_DIR} "
                           "and refresh the node (R) or restart ComfyUI.")
    path = folder_paths.get_full_path("loras", name[len("loras/"):]) if name.startswith("loras/") \
        else folder_paths.get_full_path(FOLDER, name)
    if not path or not os.path.isfile(path):
        raise RuntimeError(f"SnapRef Moss: adapter '{name}' was not found (looked in {_ADAPTER_DIR} and models/loras).")
    return path


def input_images() -> list:
    root = Path(folder_paths.get_input_directory())
    files = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            try:
                files.append(path.resolve().relative_to(root.resolve()).as_posix())
            except ValueError:
                continue
            if len(files) >= 2000:
                break
    return sorted(set(files))


def image_path(name):
    # Reference assets always come from ComfyUI input; no absolute paths,
    # output/temp annotations or traversal from imported workflow state.
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / name).resolve()
    if (not name or Path(name).is_absolute() or not path.is_relative_to(root)
            or not path.is_file() or path.suffix.lower() not in IMAGE_EXTS):
        raise ValueError(f"Invalid or missing SnapRef input image: {name!r}")
    return str(path)


# ---------------------------------------------------------------------------------------------------------------------
# One picture -> one reference

def _prepare(model, vae, dm, pic: Picture, background: str, max_pixels=IM.REF_MAX_PIXELS) -> RT.Reference:
    ref, geom = IM.fit_ref(pic.rgb, max_pixels)                  # configurable cap, sides multiples of 16
    grid = IM.grid(*ref.size)
    keep, src = None, "every key"
    if background != "keep":
        fg_px = None
        if pic.alpha is not None:                                # transparency (or the MASK input) is the foreground
            fg_px, src = IM.fit_mask(pic.alpha, (geom[0], geom[1]), tuple(geom[2:])), "alpha"
        else:
            try:
                fg_px, src = matting.isnetis_mask(ref), "isnetis"
            except matting.Unavailable as e:
                if background == "remove":
                    raise RuntimeError(f"SnapRef Moss: background 'remove' needs a foreground mask. {e}") from e
                _warn_once(f"background not removed, every key of the picture is read: {e}")
                src = "every key, no background removal"
        if fg_px is not None:
            keep = np.flatnonzero(IM.token_mask_from_pixels(fg_px, IM.MASK_THRESHOLD))
            if not len(keep):                                    # training: no foreground token -> every key
                keep, src = None, src + " found nothing, every key"
    img = torch.from_numpy(IM.pixels(ref))[None]
    raw = vae.encode(img[:, :, :, :3])
    try:
        latent = model.get_model_object("process_latent_in")(raw)
    except Exception:  # noqa: BLE001 - an older ModelPatcher
        latent = model.model.process_latent_in(raw)
    channels = getattr(dm, "latent_channels", None)
    if latent.ndim != 4 or tuple(latent.shape[-2:]) != tuple(grid) or (channels is not None and latent.shape[1] != channels):
        raise RuntimeError(f"SnapRef Moss: the VAE gave a latent of shape {tuple(latent.shape)} for a {ref.size[0]}x{ref.size[1]} "
                           f"picture; MOSS-Image needs {channels or '?'} channels on a {grid[1]}x{grid[0]} grid. "
                           "Connect the VAE that belongs to MOSS-Image.")
    total = grid[0] * grid[1]
    note = f"{pic.label} {ref.size[0]}x{ref.size[1]}, keys {total if keep is None else len(keep)}/{total} ({src}), weight {pic.weight:g}"
    return RT.Reference(latent, None if keep is None else torch.from_numpy(keep), pic.weight, note)


@lru_cache(maxsize=16)
def _sha256(path, mtime_ns, size):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _character_adapter(style):
    if style.character is not None:
        return style.character
    expected = style.meta["branch"]["base_sha256"]
    # Only search registered adapters, never a path embedded in downloaded metadata.
    for name in sorted(adapter_files(), key=lambda n: "base" not in n.lower()):
        path = adapter_path(name)
        if path == style.path:
            continue
        st = os.stat(path)
        if _sha256(path, st.st_mtime_ns, st.st_size) == expected:
            return AD.load(path)
    raise RuntimeError("SnapRef Moss: install the exact base adapter for this style file in "
                       f"models/snapref_moss (SHA-256 {expected[:12]}…).")


def _roles(text):
    if not text or text == "image":
        return ["char", "style"] + ["char"] * (MAX_CARDS - 2)
    parts = [s.strip() for s in text.split(",")]
    return [parts[i] if i < len(parts) and parts[i] in ("cs", "char", "style")
            else ("style" if i else "char") for i in range(MAX_CARDS)]


def _style_file(meta):
    return meta.get("arm") == "v4_style" and bool((meta.get("branch") or {}).get("base_sha256"))

