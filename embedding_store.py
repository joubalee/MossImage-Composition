"""Read Kromoss prefix embedding tables without importing the standalone node pack.

The interoperable format is described by lodestones/kromoss-artist-embeddings
(MIT code, separately licensed weights). Only safetensors in model folders are
read; the UI searches header/sidecar metadata without loading the tensors.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

DIM = 4096
MAX_PREFIX_TOKENS = 128
FOLDER = "artist_embeddings"


def register_folder():
    import folder_paths
    if FOLDER not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[FOLDER] = ([str(Path(folder_paths.models_dir) / FOLDER)], {".safetensors"})


def list_files():
    import folder_paths
    register_folder()
    return sorted({(FOLDER + "/" if folder == FOLDER else "") + name
                   for folder in ("embeddings", FOLDER)
                   for name in folder_paths.get_filename_list(folder)
                   if name.lower().endswith(".safetensors")})


def resolve_file(name):
    import folder_paths
    register_folder()
    if not isinstance(name, str) or name not in list_files():
        raise ValueError(f"Embedding table not found in models/embeddings or models/{FOLDER}: {name!r}")
    folder, filename = (FOLDER, name[len(FOLDER) + 1:]) if name.startswith(FOLDER + "/") else ("embeddings", name)
    path = folder_paths.get_full_path(folder, filename)
    if not path:
        raise FileNotFoundError(name)
    return Path(path)


def _signature(path):
    if path.is_file():
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)
    return (str(path), None, None)


def file_signature(path):
    path = Path(path)
    return tuple(_signature(p) for p in (path, path.with_suffix(".json"),
                                          path.with_name(path.stem + "_artists.json"), path.parent / "artists.json"))


@lru_cache(maxsize=32)
def _read_header(signature):
    from safetensors import safe_open
    path = Path(signature[0][0])
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        key = "weight" if "weight" in keys else keys[0] if len(keys) == 1 else None
        if key is None:
            raise ValueError("Expected a Kromoss weight tensor or a single standalone concept tensor")
        shape = tuple(handle.get_slice(key).get_shape())
        meta = handle.metadata() or {}
    if len(shape) not in (1, 2, 3) or shape[-1] != DIM or any(n <= 0 for n in shape):
        raise ValueError(f"Expected [N, {DIM}] or [N, K, {DIM}] embeddings, found {shape}")
    vocab = None
    for sidecar in signature[1:3]:
        if sidecar[1] is not None:
            vocab = json.loads(Path(sidecar[0]).read_text(encoding="utf-8"))
            break
    if vocab is None and meta.get("vocab_json"):
        vocab = json.loads(meta["vocab_json"])
    if vocab is None and signature[3][1] is not None:
        vocab = json.loads(Path(signature[3][0]).read_text(encoding="utf-8"))
    if vocab is None:
        if meta.get("vocab_sha256"):
            raise ValueError("Table requires a matching vocabulary sidecar")
        # A standalone trained concept can contain one or more prefix tokens.
        return key, shape, (), {}, True
    names = vocab if isinstance(vocab, list) else vocab.get("artists") if isinstance(vocab, dict) else None
    if len(shape) < 2 or not isinstance(names, list) or len(names) != shape[0] or not all(isinstance(n, str) and n for n in names):
        raise ValueError("Embedding table row count does not match its vocabulary")
    version = int(vocab.get("version", 1)) if isinstance(vocab, dict) else 1
    digest = hashlib.sha256(json.dumps({"version": version, "artists": names}, ensure_ascii=False,
                                       separators=(",", ":")).encode()).hexdigest()
    for expected in (meta.get("vocab_sha256"), vocab.get("sha256") if isinstance(vocab, dict) else None):
        if expected and expected != digest:
            raise ValueError("Embedding table vocabulary checksum mismatch")
    counts = vocab.get("counts", {}) if isinstance(vocab, dict) else {}
    if isinstance(counts, list):
        counts = dict(zip(names, counts))
    if not isinstance(counts, dict):
        counts = {}
    return key, shape, tuple(names), counts, False


def read_header(path):
    return _read_header(file_signature(path))


def search(path, query="", offset=0, limit=50):
    _, _, names, counts, standalone = read_header(path)
    if standalone:
        return {"standalone": True, "concepts": [], "matched": 0, "next_offset": None}
    q = query.strip().lstrip("@").lower().replace("_", " ")
    ranked = []
    for name in names:
        alt = name.lower().replace("_", " ")
        if q in alt:
            rank = 0 if alt == q else 1 if alt.startswith(q) else 2
            ranked.append((rank, -int(counts.get(name, 0)), name))
    ranked.sort()
    offset, limit = max(0, int(offset)), max(1, min(int(limit), 100))
    entries = [item[2] for item in ranked[offset:offset + limit]]
    end = offset + len(entries)
    return {"standalone": False, "concepts": entries, "matched": len(ranked),
            "next_offset": end if entries and end < len(ranked) else None}


def _resolve_specs(spec, names):
    exact = {name.lower(): i for i, name in enumerate(names)}
    alternate = {}
    for i, name in enumerate(names):
        alternate.setdefault(name.lower().replace("_", " "), i)

    def lookup(raw):
        low = raw.strip().lower()
        for candidate in (low, low[1:] if low.startswith("@") else low):
            if candidate in exact:
                return exact[candidate]
            if candidate.replace("_", " ") in alternate:
                return alternate[candidate.replace("_", " ")]
        return None

    entries = []
    for raw in re.split(r"[,\n]+", spec):
        raw = raw.strip()
        if not raw:
            continue
        weight = 1.0
        index = lookup(raw)
        if index is None:
            candidate = raw[1:-1].strip() if raw.startswith("(") and raw.endswith(")") else raw
            match = re.fullmatch(r"(.+?):\s*([0-9]*\.?[0-9]+)", candidate)
            if match:
                index, weight = lookup(match[1]), float(match[2])
        if index is None:
            raise ValueError(f"Unknown embedding concept: {raw!r}")
        if not math.isfinite(weight):
            raise ValueError("Concept weight must be finite")
        if weight > 0:
            entries.append((index, weight))
    return entries


def load_prefix(path, concepts, strength):
    """Load selected rows only; return [K,D] and original Kromoss linear logit weights."""
    import torch
    from safetensors import safe_open
    key, shape, names, _, standalone = read_header(path)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        weights = handle.get_slice(key)
        if tuple(weights.get_shape()) != shape:
            raise ValueError("Embedding table changed during loading; try again")
        if standalone:
            if concepts.strip():
                raise ValueError("Standalone concept files have no vocabulary; clear the concept field")
            if math.prod(shape[:-1]) > MAX_PREFIX_TOKENS:
                raise ValueError("Standalone concept has too many prefix tokens; a named table needs a vocabulary")
            prefix = weights[:].reshape(-1, DIM).float()
            biases = [2.0 * (strength - 1.0)] * prefix.shape[0]
        else:
            entries = _resolve_specs(concepts, names)
            if not entries:
                raise ValueError("Choose at least one nonzero-weight concept from the embedding table")
            if len(entries) * math.prod(shape[1:-1]) > MAX_PREFIX_TOKENS:
                raise ValueError("Too many selected prefix tokens")
            vectors, biases = [], []
            for index, weight in entries:
                vec = weights[index:index + 1].reshape(-1, DIM).float()
                vectors.append(vec)
                biases.extend([2.0 * (weight * strength - 1.0)] * vec.shape[0])
            prefix = torch.cat(vectors)
    if not torch.isfinite(prefix).all() or not all(math.isfinite(b) for b in biases):
        raise ValueError("Nonfinite embedding weights or attention bias")
    return prefix, biases


