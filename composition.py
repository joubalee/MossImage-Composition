"""Versioned editor state and independent CPU-only native prompt compiler."""
import json
import math
import re

VERSION = 1
DEFAULT_WIDTH, DEFAULT_HEIGHT = 1024, 1024
LABELS = ("character", "object", "text")
CANVASES = ("single", "multi_panel", "collage")
MODES = ("auto", "layout_json", "caption", "hybrid")
MAX_REGIONS = 128
MAX_ADAPTERS = 32
MAX_STATE_BYTES = 2 * 1024 * 1024
SNAPREF_MODES = ("Auto", "Character", "Style", "Character & Style", "Mix")
SNAPREF_BACKGROUNDS = ("auto", "keep", "remove")
SNAPREF_ROLES = ("char", "style", "cs")
MAX_SNAPREF_IMAGES = 8
DEFAULT_REFERENCE_PIXELS = 524_288
MAX_REFERENCE_PIXELS = 268_435_456
MAX_REFERENCE_TOKENS = 1_048_576
MAX_CANVAS_MP = 268.435456
COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")


def default_snapref():
    return {"enabled": False, "adapter": "", "mode": "Auto", "strength": 1.0,
            "fidelity": 1.0, "background": "auto", "character_strength": 1.0,
            "style_strength": 1.0, "multi_character": False, "images": []}


def default_state():
    return {
        "version": VERSION, "width": DEFAULT_WIDTH, "height": DEFAULT_HEIGHT,
        "summary": {"caption": "", "negative": "", "meta": [], "canvas": "single", "palette": [],
                    "loras": [], "embeddings": [], "snapref": default_snapref()},
        "regions": [], "settings": {"output_mode": "auto", "auto_position": False,
                                   "snap": True, "grid": 16, "feather": 0.05,
                                   "underlay_opacity": 0.65, "show_grid": False,
                                   "show_guides": True, "guide_columns": 3, "guide_rows": 3,
                                   "show_golden": False, "golden_angle": 0, "golden_flip_x": False, "golden_flip_y": False,
                                   "golden_scale": 1, "golden_opacity": 0.75, "golden_x": 0.5, "golden_y": 0.5,
                                   "golden_rectangles": True,
                                   "target_mp": 1.05, "target_ratio": "1:1",
                                   "snapref_max_pixels": DEFAULT_REFERENCE_PIXELS,
                                   "snapref_token_budget": 0, "snapref_auto_fit": False},
    }


def obj(v, field):
    if not isinstance(v, dict):
        raise ValueError(f"{field} must be an object")
    return v


def string(v, field):
    if not isinstance(v, str):
        raise ValueError(f"{field} must be text")
    return v


def boolean(v, field):
    if type(v) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return v


def number(v, field, low, high):
    if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
        raise ValueError(f"{field} must be between {low} and {high}")
    return v


def integer(v, field, low, high):
    if type(v) is not int or not low <= v <= high:
        raise ValueError(f"{field} must be an integer between {low} and {high}")
    return v


def default_target_ratio(width, height):
    for r in ("1:1","3:2","2:3","4:3","3:4","5:4","4:5","16:9","9:16","21:9","9:21"):
        a,b = map(int,r.split(":"))
        if abs(width/height-a/b) < .018:
            return r
    return f"{width}:{height}"


def default_target_mp(width,height):
    actual = width*height/1e6
    return min(MAX_CANVAS_MP, round(actual, 4 if actual < .01 else 2))


def target_ratio(v):
    if not isinstance(v, str) or not re.fullmatch(r"[1-9][0-9]{0,4}:[1-9][0-9]{0,4}", v):
        raise ValueError("target_ratio must be a positive width:height ratio")
    return v


def choice(v, field, allowed):
    if v not in allowed:
        raise ValueError(f"{field}: expected one of {', '.join(allowed)}")
    return v


def strings(v, field):
    if not isinstance(v, list) or len(v) > 256:
        raise ValueError(f"{field} must be an array of up to 256 strings")
    return [s.strip() for s in (string(x, field) for x in v) if s.strip()]


def adapters(v, kind, field):
    if not isinstance(v, list) or len(v) > MAX_ADAPTERS:
        raise ValueError(f"{field}: at most {MAX_ADAPTERS} entries")
    result = []
    for i, a in enumerate(v):
        tag = f"{field}[{i}]"
        a = obj(a, tag)
        entry = {"file": string(a.get("file", ""), tag + ".file"),
                 "strength": number(a.get("strength", 1), tag + ".strength",
                                    -4 if kind == "loras" else 0, 4),
                 "enabled": boolean(a.get("enabled", True), tag + ".enabled")}
        if kind == "embeddings":
            entry["concepts"] = string(a.get("concepts", ""), tag + ".concepts")
        result.append(entry)
    return result


def snapref(v, field):
    v = obj(v, field)
    d = default_snapref()
    images = v.get("images", [])
    if not isinstance(images, list) or len(images) > MAX_SNAPREF_IMAGES:
        raise ValueError(f"{field}: up to {MAX_SNAPREF_IMAGES} images")
    result = {
        "enabled": boolean(v.get("enabled", d["enabled"]), field + ".enabled"),
        "adapter": string(v.get("adapter", ""), field + ".adapter"),
        "mode": choice(v.get("mode", d["mode"]), field + ".mode", SNAPREF_MODES),
        "background": choice(v.get("background", d["background"]), field + ".background", SNAPREF_BACKGROUNDS),
        "multi_character": boolean(v.get("multi_character", False), field + ".multi_character"),
        "images": [],
    }
    for k in ("strength", "fidelity", "character_strength", "style_strength"):
        result[k] = number(v.get(k, d[k]), field + "." + k, 0, 1 if k == "fidelity" else 2)
    for i, image in enumerate(images):
        image = obj(image, field + ".image")
        result["images"].append({
            "file": string(image.get("file", ""), field + ".image.file"),
            "weight": number(image.get("weight", 1), field + ".image.weight", 0, 2),
            "role": choice(image.get("role", "char" if i == 0 else "style"), field + ".image.role", SNAPREF_ROLES),
        })
    return result


def active_snapref(scope):
    s = scope["snapref"]
    return s["enabled"] and s["strength"] > 0 and any(i["file"] and i["weight"] > 0 for i in s["images"])


def parse_state(value):
    if isinstance(value, str):
        if len(value.encode("utf-8")) > MAX_STATE_BYTES:
            raise ValueError("Composition state exceeds 2 MiB")
        value = json.loads(value)
    source = obj(value, "Composition")
    if type(source.get("version")) is not int or source["version"] != VERSION:
        raise ValueError(f"Expected composition version {VERSION}")
    result = default_state()
    for k in ("width", "height"):
        v = source.get(k, result[k])
        if type(v) is not int or not 16 <= v <= 16384 or v % 16:
            raise ValueError(f"{k} must be a multiple of 16 between 16 and 16384")
        result[k] = v
    summary = obj(source.get("summary", {}), "summary")
    result["summary"] = {
        "caption": string(summary.get("caption", ""), "summary.caption"),
        "negative": string(summary.get("negative", ""), "summary.negative"),
        "meta": strings(summary.get("meta", []), "summary.meta"),
        "canvas": choice(summary.get("canvas", "single"), "summary.canvas", CANVASES),
        "palette": strings(summary.get("palette", []), "summary.palette"),
        "loras": adapters(summary.get("loras", []), "loras", "summary.loras"),
        "embeddings": adapters(summary.get("embeddings", []), "embeddings", "summary.embeddings"),
        "snapref": snapref(summary.get("snapref", {}), "summary.snapref"),
    }
    settings = obj(source.get("settings", {}), "settings")
    result["settings"].update({
        "output_mode": choice(settings.get("output_mode", "auto"), "output mode", MODES),
        "auto_position": boolean(settings.get("auto_position", False), "auto position"),
        "snap": boolean(settings.get("snap", True), "snap"),
        "grid": number(settings.get("grid", 16), "grid", 1, 256),
        "feather": number(settings.get("feather", 0.05), "LoRA feather", 0, 0.5),
        "underlay_opacity": number(settings.get("underlay_opacity", 0.65), "underlay opacity", 0, 1),
        "show_grid": boolean(settings.get("show_grid", False), "show grid"),
        "show_guides": boolean(settings.get("show_guides", True), "composition guides"),
        "guide_columns": integer(settings.get("guide_columns", 3), "guide columns", 1, 16),
        "guide_rows": integer(settings.get("guide_rows", 3), "guide rows", 1, 16),
        "show_golden": boolean(settings.get("show_golden", False), "golden ratio guide"),
        "golden_angle": number(settings.get("golden_angle", 0), "golden rotation", 0, 360),
        "golden_flip_x": boolean(settings.get("golden_flip_x", False), "golden horizontal flip"),
        "golden_flip_y": boolean(settings.get("golden_flip_y", False), "golden vertical flip"),
        "golden_scale": number(settings.get("golden_scale", 1), "golden scale", 0.25, 2),
        "golden_opacity": number(settings.get("golden_opacity", 0.75), "golden opacity", 0.1, 1),
        "golden_x": number(settings.get("golden_x", 0.5), "golden center x", 0, 1),
        "golden_y": number(settings.get("golden_y", 0.5), "golden center y", 0, 1),
        "golden_rectangles": boolean(settings.get("golden_rectangles", True), "golden subdivisions"),
        "target_mp": number(settings.get("target_mp", default_target_mp(result["width"], result["height"])), "target megapixels", .000001, MAX_CANVAS_MP),
        "target_ratio": target_ratio(settings.get("target_ratio", default_target_ratio(result["width"],result["height"]))),
        "snapref_max_pixels": integer(settings.get("snapref_max_pixels", DEFAULT_REFERENCE_PIXELS), "SnapRef reference pixels", 0, MAX_REFERENCE_PIXELS),
        "snapref_token_budget": integer(settings.get("snapref_token_budget", 0), "SnapRef token budget", 0, MAX_REFERENCE_TOKENS),
        "snapref_auto_fit": boolean(settings.get("snapref_auto_fit", False), "SnapRef auto-fit budget"),
    })
    regions = source.get("regions", [])
    if not isinstance(regions, list) or len(regions) > MAX_REGIONS:
        raise ValueError(f"regions must be an array of at most {MAX_REGIONS} entries")
    seen = set()
    for i, raw in enumerate(regions):
        field = f"Region {i + 1}"
        r = obj(raw, field)
        rid = string(r.get("id", ""), field + ".id")
        if not rid or rid in seen:
            raise ValueError("Region IDs must be nonempty and unique")
        seen.add(rid)
        box = r.get("box")
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError(f"{field}: box must be normalized xyxy")
        x0, y0, x1, y1 = [number(v, field + ".box", 0, 1) for v in box]
        if x0 >= x1 or y0 >= y1:
            raise ValueError(f"{field}: box must have positive area")
        color = string(r.get("color", "#5dc5bd"), field + ".color")
        if not COLOR.fullmatch(color):
            raise ValueError(f"{field}: use a six-digit hex display color")
        presets = obj(r.get("presets", {}), field + ".presets")
        lettering = obj(r.get("lettering", {}), field + ".lettering")
        result["regions"].append({
            "id": rid, "name": string(r.get("name", field), field + ".name"),
            "label": choice(r.get("label", "object"), field + ".label", LABELS),
            "box": [x0, y0, x1, y1], "color": color,
            "enabled": boolean(r.get("enabled", True), field + ".enabled"),
            "locked": boolean(r.get("locked", False), field + ".locked"),
            "caption": string(r.get("caption", ""), field + ".caption"),
            "negative": string(r.get("negative", ""), field + ".negative"),
            "text": string(r.get("text", ""), field + ".text"),
            "tags": strings(r.get("tags", []), field + ".tags"),
            "palette": strings(r.get("palette", []), field + ".palette"),
            "presets": {k: string(presets.get(k, ""), field + "." + k)
                        for k in ("framing", "angle", "focus", "lens")},
            "lettering": {k: string(lettering.get(k, ""), field + "." + k)
                          for k in ("usage", "shape", "structure", "font", "weight", "size", "color", "outline", "shadow", "direction", "bubble_fill", "bubble_border", "border_weight", "tail", "surface")},
            "loras": adapters(r.get("loras", []), "loras", field + ".loras"),
            "embeddings": adapters(r.get("embeddings", []), "embeddings", field + ".embeddings"),
            "snapref": snapref(r.get("snapref", {}), field + ".snapref"),
        })
    return result


def active_regions(state):
    return [r for r in state["regions"] if r["enabled"]]


def active_adapters(region, kind):
    return [a for a in region[kind] if a["enabled"] and a["file"] and a["strength"] != 0]


def centered_box(box, width, height):
    x0, y0, x1, y1 = box
    return [math.floor(round(y0 * height, 9)) - height // 2,
            math.floor(round(x0 * width, 9)) - width // 2,
            math.ceil(round(y1 * height, 9)) - height // 2,
            math.ceil(round(x1 * width, 9)) - width // 2]


def position_hint(box):
    x0, y0, x1, y1 = box
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    return f"{'upper' if y < .34 else 'lower' if y > .66 else 'middle'} {'left' if x < .34 else 'right' if x > .66 else 'center'}"


def caption_for(region, hints):
    parts = [region["caption"].strip()]
    if region["label"] == "text":
        parts += [f"{k.replace('_', ' ')}: {v.strip()}" for k, v in region["lettering"].items() if v.strip()]
    else:
        parts += [v.strip() for v in region["presets"].values() if v.strip()]
    if hints:
        parts.append("Placement: " + position_hint(region["box"]))
    return "; ".join(p for p in parts if p)


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def negative_plan(state):
    base = state["summary"]["negative"].strip()
    return {"global": base, "regions": [
        {"id": r["id"], "name": r["name"], "box": r["box"],
         "prompt": "\n".join(p for p in (base, r["negative"].strip()) if p)}
        for r in active_regions(state) if r["negative"].strip()
    ]}


def compile_state(value):
    state = parse_state(value)
    w, h = state["width"], state["height"]
    src = state["summary"]
    summary = {"caption": src["caption"].strip()}
    if src["meta"]:
        summary["meta"] = src["meta"]
    summary["canvas"] = src["canvas"]
    if src["palette"]:
        summary["palette"] = src["palette"]
    items, warnings = [], []
    if not summary["caption"]:
        warnings.append("Scene caption is empty.")
    for r in active_regions(state):
        caption = caption_for(r, state["settings"]["auto_position"])
        item = {"label": r["label"], "caption": caption, "bbox": centered_box(r["box"], w, h)}
        if not caption:
            warnings.append(f"{r['name']}: empty region caption.")
        if r["label"] == "text":
            item["text"] = r["text"]  # exact whitespace, punctuation and line breaks
            if not r["text"].strip():
                warnings.append(f"{r['name']}: no literal text entered.")
        for k in ("tags", "palette"):
            if r[k]:
                item[k] = r[k]
        items.append(item)
    layout = {"summary": summary, "items": items, "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
    native = dump(layout)
    prose = [summary["caption"]]
    if src["meta"]:
        prose.append("Style: " + ", ".join(src["meta"]))
    if src["canvas"] != "single":
        prose.append("Canvas: " + src["canvas"].replace("_", " "))
    if src["palette"]:
        prose.append("Palette: " + ", ".join(src["palette"]))
    for item in items:
        p = item["caption"]
        if "text" in item:
            p += ("\n" if p else "") + "Text: " + item["text"]
        for k in ("tags", "palette"):
            if k in item:
                p += ("\n" if p else "") + k.capitalize() + ": " + ", ".join(item[k])
        prose.append(p)
    caption = "\n\n".join(p for p in prose if p)
    mode = state["settings"]["output_mode"]
    if mode == "auto":
        mode = "layout_json" if items else "caption"
    if mode == "layout_json" and not items:
        warnings.append("No active regions; sending the scene as prose instead of an empty layout.")
        mode = "caption"
    prompt = native if mode == "layout_json" else caption if mode == "caption" else caption + ("\n\n" if caption else "") + native
    if mode == "caption" and items:
        warnings.append("Caption mode omits native spatial coordinates.")
    return {"state": state, "prompt": prompt, "layout": layout, "native_json": native,
            "negative": negative_plan(state), "warnings": warnings, "mode": mode, "width": w, "height": h}
