# MOSS Image Composition

A visual prompting suite for **MOSS-Image and Kromoss in ComfyUI**. Build a scene, draw bounding boxes for characters and objects, and give each region its own prompts, LoRAs, learned embeddings and SnapRef images — all in one node.

## Installation

1. Open a terminal in `ComfyUI/custom_nodes` and clone the repository:

   ```bash
   git clone https://github.com/joubalee/MossImage-Composition.git
   ```

   Alternatively, download and extract the repository into `ComfyUI/custom_nodes/MossImage-Composition`.
2. Restart ComfyUI and refresh the browser.
3. Add **MOSS Image Composition** from `conditioning/MOSS`.

Use a recent ComfyUI version with native MOSS-Image support (0.43.0 or newer for SnapRef). The node uses ComfyUI's existing Python dependencies. No other custom node pack is required. Model weights, LoRAs, embeddings and SnapRef adapters are not bundled.

## Quick start

Open [the example workflow](workflows/MOSS_Composition_Kromoss.json) in ComfyUI. It contains a lively park-bench conversation between an anthropomorphic dog man and cat woman, with two unlocked character boxes. Select the appropriate model, MOSS Qwen text encoder and FLUX.2 VAE for your installation.

The example uses an 8-step DMD LoRA with Kromoss, Euler, simple scheduling and CFG 1.7. Select the matching LoRA or remove/bypass its loader if you do not use DMD; use sampling settings appropriate to your model.

For a custom workflow:

- Connect your MOSS **MODEL** and **CLIP** to Composition.
- Connect the **VAE** to Composition if using SnapRef, and to VAE Decode as usual.
- Wire Composition's **model**, **positive** and **negative** outputs to your sampler.
- Wire **width** and **height** to Empty Flux 2 Latent Image, then connect that latent to the sampler.
- Decode and save the sampler's output normally. The optional **prompt** output is the compiled text.

The optional `reference_image` input and **Reference** button are visual canvas underlays only, not image conditioning. Use the SnapRef panels to condition on images.

## Using the editor

| Tab | What you can do |
| --- | --- |
| **Scene** | Global positive/negative prompt, medium/style, canvas type, palette, LoRAs, embeddings and SnapRef. |
| **Region** | Character, object/background or text boxes; local prompts, tags, palette, composition presets, typography, adapters and numeric geometry. |
| **Advanced** | Exact dimensions, prompt format, pixel snapping, composition guides, adapter feathering, reference opacity, SnapRef limits and region templates. |
| **Preview** | Inspect or copy the actual native MOSS JSON/prose and regional negative-conditioning plan. |

Choose a target aspect ratio and megapixels; dimensions are rounded to multiples of 16 while the target stays unchanged. Resize the node in both directions. The canvas and inspector fit the available space.

- **Draw region** creates a box. Drag it or its corners to move or resize. Layer controls enable, lock, duplicate, delete and reorder boxes.
- Shift-click for multiple selection; align/distribute in the inspector. Alt temporarily inverts pixel snapping. The default 3×3 composition grid is independent of pixel snapping. Advanced → Composition guides also offers an independently toggleable golden-ratio spiral, with rotation, flips, scale, placement, opacity and optional construction squares. Both are visual aids only.
- Ctrl/Cmd+C, V, D, Z copy, paste, duplicate and undo; Ctrl/Cmd+Shift+Z redoes. Arrow keys nudge, Shift+arrow nudges 16 pixels.
- Save templates under Region → Geometry & templates. Export/import templates in Advanced, or use the footer to export/import the entire composition. Try [the example scene](examples/park_bench.json).

**Privacy:** workflows and composition exports include prompts, adapter filenames and reference image paths. Reference image bytes are not embedded by this node. Templates live in browser local storage until exported. Review your own exports before sharing.

## Prompting and adapters

Auto prompt mode emits native MOSS layout JSON when regions exist, or prose for a scene without regions. Caption, native JSON and hybrid modes are also available. Layout coordinates follow the [OpenMOSS specification](https://github.com/OpenMOSS/MOSS-Image/tree/main/skills/moss-image-prompt-enhancer). Conventional negative conditioning is separate from the positive JSON.

### Global and regional LoRAs

Add LoRAs in Scene or in a region's LoRAs panel; models come from `models/loras` (including configured extra paths). Global LoRAs patch the diffusion model only, not CLIP. Regional LoRA/LoHa/LoKr deltas apply to image tokens inside the BBOX, with adjustable edge feathering. DoRA and other non-additive regional adapters are not supported. Multiple adapters in one region stack. In overlapping regions, the strongest absolute adapter influence wins, with higher layers breaking ties.

### Kromoss embeddings

Add entries from `models/embeddings` or `models/artist_embeddings`. Supported learned prefix tables contain 4096-dimensional Qwen hidden-state vectors in safetensors, with embedded vocabulary or a supported JSON sidecar. Search the vocabulary and select concepts (e.g. `@artist_a, @character_b:0.8`); standalone vectors use an empty concept field.

Global prefixes are visible throughout the scene and use native MOSS conditioning when no regional embeddings are active. Regional prefixes are isolated in text/image attention by box ownership. There is a shared 128-prefix-token limit. Connect both Composition's model and positive outputs to the same sampler. Regional prefix attention does not support cropped/masked positive conditioning or seamless tiling.

### SnapRef

1. Put compatible SnapRef Moss adapter files in `models/snapref_moss` (SnapRef files in `models/loras` are also detected).
2. Enable **Global SnapRef** in Scene, or **SnapRef** in a region. Select an adapter and mode.
3. Add reference images from ComfyUI's input folder or upload them directly in the panel.
4. Start with strength, fidelity and image weight at 1. Use Character, Style, Character & Style, Auto or Mix. Style reads require a compatible v4 style adapter; Mix assigns an individual role to each image. Lower fidelity lets the CFG negative branch read more reference attention.

Character background **Auto** uses transparency or a locally available ISNet matting model (optional `onnxruntime`); otherwise the image is kept intact. **Keep** retains the background, and **Remove** requires a mask or the local matting model. Style reads keep backgrounds. No automatic model download is performed.

#### Reference memory settings

In **Advanced → SnapRef settings**:

| Setting | Default | Behavior |
| --- | --- | --- |
| Max pixels per reference | 524,288 | Upstream reference resolution limit (about 0.52 MP). Set 0 to keep original resolution, aligned to 16 pixels. |
| Total reference token budget | 0 (unlimited) | Upstream has no combined token limit. Set a positive limit to protect VRAM. |
| Auto-fit references to budget | Off | With a nonzero budget, downscale reference streams before encoding to fit their combined pre-matting token count. |

One token represents a 16×16 reference area; separate character and style banks both count. Matting can reduce the retained token count. The status and Advanced panel show the most recent encoding's retained tokens. Large caches can consume several GB of VRAM; unlimited is not a guarantee that a workload will fit. Use a lower pixel cap or a budget such as 4096–8192 for multiple references.

Global SnapRef and regional reads stack; the topmost active regional reference wins overlaps. Regional reads are directly masked, but indirect influence can spread through ordinary attention. Up to 8 active groups, 8 cards per group, 16 active images total and 2 distinct adapter files are supported. Do not combine integrated SnapRef with the standalone SnapRef node or native MOSS edit-reference latents.

### Regional negatives

Regional negatives use separate full-canvas CFG predictions, blended by disjoint BBOX masks; topmost negative-bearing regions win overlaps. Identical negative prompts share one prediction. They require CFG above 1 and distinct prompts can add sampling cost. Negative prompt effectiveness depends on the model, and can be weak even at high CFG.

### Performance

No particular attention backend is required. Scene-only embeddings preserve the model's native attention implementation. Regional embeddings retain exact spatial key isolation, and small regional LoRAs process only their nonzero-weight image tokens. For a speed comparison, keep resolution, seed, sampler, CFG and adapters identical; compare warmed-up sampling times rather than the first model load. Distinct regional negatives and large SnapRef banks can still be expensive.

## Development and credits

Run the standalone compiler tests with `python -m unittest discover -s tests` and frontend unit tests with `node --test tests/*.test.mjs`. Model-wrapper tests require ComfyUI and PyTorch (add the ComfyUI root to `PYTHONPATH` and use its Python environment with CPU mode). The optional Playwright fixture is `node tests/browser_smoke.mjs`.

This project is MIT licensed, with portions adapted from the original BBOX prompter and Apache-2.0 SnapRef Moss. See [NOTICE.md](NOTICE.md) and the accompanying licenses for credits. Regional adapter and reference isolation is experimental; adherence to the box is not guaranteed.
