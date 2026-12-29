# Credits and third-party code

- Regional LoRA and prefix embedding implementations draw from MossImage-BBOX-Prompter (MIT, commit cfd9ad2). Regional LoRA code credits Generation3dX and CliffNodes; see [LICENSE-regional-lora](LICENSE-regional-lora).
- Kromoss prefix embedding interoperability follows lodestones' published kromoss-artist-embeddings format.
- The independent prompt compiler follows the [OpenMOSS layout vocabulary](https://github.com/OpenMOSS/MOSS-Image/tree/main/skills/moss-image-prompt-enhancer) and ComfyUI's MOSSImageLayoutPrompt coordinate convention.
- SnapRef integration adapts ComfyUI-SnapRef-Moss v4.1.0 (Apache-2.0; see [LICENSE-snapref](LICENSE-snapref)). It retains the original adapter loading, reference encoding, preprocessing and attention operations in `snapref_core/` and `snapref_assets.py`. Composition adds spatially scoped reference reads, configurable reference resolution/budget, a separate runtime namespace and local-only optional matting.

No model weights are bundled.
