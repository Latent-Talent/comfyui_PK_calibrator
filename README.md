# ComfyUI PK Calibrator

An application-wide prompt dataset manager and local-model Plato Key calibration extension for ComfyUI. It helps use a larger, more capable language model as a replacement text encoder for supported diffusion architectures, by fitting a Plato Key that maps the source encoder's hidden states into the representation expected by the original target encoder.

Supported calibration presets: **Krea 2**, **MOSS-Image**, experimental **FLUX.3 (text only)**, experimental **Anima**, and experimental **MiniMax H3 Video (text only)** on h3-test. The dataset manager is independent of the diffusion architecture.

Requires a recent [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with compatible native model loading and custom extension support. The LLM rewriting feature also requires native text generation (TextGenerateV2).

## Features

| Area | Functionality |
| --- | --- |
| Collect | Civitai image-prompt metadata and four streaming Hugging Face text datasets; named sets in a shared SQLite library |
| Process | Metadata filters, seeded random samples or index ranges, cleaning, exact/approximate lexical deduplication, word-length balancing, popularity preference |
| LLM modification | Native ComfyUI CLIP loading and text generation; instruction-based editing, rolling reference history, previews, cancellation |
| Prepare | Weighted source composition, reproducible selection, coverage statistics, fixed training/validation split |
| Calibrate | Local source/target checkpoints, architecture presets, four closed-form projection methods, optional low-rank ridge refinement, prepared dataset integration |
| Library | Shared prompt storage, provenance, processing reports, confirmed deletion, legacy JSONL import |

Collect, Process, Review, Prepare and Calibrate are available in a single application-wide modal. Self-contained calibration and inference nodes are included; no other custom-node repository is required.

## Installation

From your ComfyUI installation, using its own Python environment:

```bash
cd ~/ComfyUI/custom_nodes
git clone https://github.com/Latent-Talent/comfyui_PK_calibrator.git
~/ComfyUI/.venv/bin/python -m pip install datasets
```

Skip cloning repositories that are already installed. The datasets package is needed for Hugging Face streaming.

If upgrading from an older standalone calibrator, move the old ComfyUI-PlatoKeys-Calibrator or ComfyUI-PlatoKey-Calibrator extension directories outside custom_nodes. Keep all existing model/data directories. Migrate old inference nodes to the Calibrator equivalents before removing the separate PlatoKeys extension. Existing workflows containing this extension's calibration node must remove it and use the modal Calibrate tab instead. Existing exported key files remain compatible.

Restart ComfyUI and refresh the browser.

## Quick start

1. Open **Dataset Manager** using the sidebar database icon or Plato Keys application menu.
2. **Collect:** import prompts from Civitai or Hugging Face into a new named set.
3. **Process:** select the set, optionally filter and limit the prompts, preview CPU processing, and save a new set. Enable local LLM modification if you want to apply an edit instruction to each prompt.
4. **Prepare:** select collected or processed sets, assign relative weights, specify total and validation counts, preview coverage, and save the prepared dataset.
5. Open **Calibrate**. Select the larger source encoder, the diffusion architecture's original target encoder, and the architecture preset.
6. Refresh the saved prompt set dropdown and select the prepared dataset. Keep custom_prompts and prompts_file empty.
7. Start calibration. Use the resulting key with the Calibrator inference nodes.

For an initial Qwen3.8-27B → Krea 2 calibration, a starting configuration is source CLIP type qwen_image, architecture krea2, target CLIP type auto, method ridge and automatic layer selection. Confirm your checkpoint is supported by your installed ComfyUI. Without a prepared dataset, use quick test before increasing the quality profile. With a prepared dataset, its saved size overrides the quality profile.


### Load Prompt Set workflow node

Add **Load Prompt Set (PK Calibrator)** from text/PK Calibrator and connect its prompt output to a text encoder or another STRING input. Choose a saved set; refresh the dropdown after collecting, processing or preparing a new set. Incomplete rewrite sets must be resumed or finalized first.

- Position is a zero-based queue counter (0 starts the selected range). The native control-after-generate widget defaults to increment and also supports fixed, decrement and randomize. Reverse order with increment starts at the last prompt; reset position to 0 to restart.
- Order: forward, reverse, shuffle (seeded permutation repeated each cycle), random (seeded independent draws, repeats allowed), or ping-pong (forward/backward without repeating endpoints).
- Start and end are inclusive, one-based stored indices. End 0 means the last prompt. Wrap repeats; hold stays at the last position of the selected traversal (for ping-pong, the end of its forward/backward period). Stride defaults to 1; higher values may skip prompts. Seed controls shuffle/random only.
- The editable prompt preview automatically loads the selected prompt. Edits affect only that selection in the workflow; the saved dataset is never modified. Use Reset prompt to restore the original. Advancing the position replaces the editor with the next source prompt. Queued jobs use edits only when their selection token matches the original prompt; subsequent batch items use their own saved text even if the browser preview has not caught up. The active edit can be stored with a saved workflow.
- Outputs: prompt, one-based stored index, total set size, active range count and set name. The node reads one prompt from SQLite and does not export or modify the dataset.
- Queue position is captured in each submitted workflow, not incremented on the server. API callers must supply the desired position for each request. Queued jobs resolve the saved set at execution time; deleting/replacing it can change results or cause a clear error.

## Documentation

- [Dataset Manager user guide](docs/dataset-manager.md): Collect, Process, LLM modification, metadata filters, selection, Prepare, settings and worked examples.
- [Calibration guide](docs/calibration.md): source/target model selection, calibration settings, key methods, quality presets, prompt handling and outputs.
- [Architecture and data storage](docs/architecture.md): database schema, provenance, queue execution, routes and operational limits.
- [Troubleshooting](docs/troubleshooting.md): collection, dataset processing, queue, calibration and update issues.

## Update

```bash
cd ~/ComfyUI/custom_nodes/comfyui_PK_calibrator
git pull
```

Restart ComfyUI and refresh the browser. Back up the prompt library and existing keys before upgrades.

## Current scope and limitations

- Calibration compatibility depends on the local engine and the native ComfyUI model loader. Not every text encoder supports autoregressive generation.
- GPU LLM rewriting reserves the native worker and can occupy it for a long time. Rewrites checkpoint each successful prompt to SQLite; interrupted jobs can resume.
- Processing and preparation coverage are lexical, not semantic. Semantic embeddings, category classification, activation caching and fitting-statistic caching are not implemented.
- The extension is designed for a trusted ComfyUI server. The Civitai credential is stored locally on the server, not encrypted. Do not expose its routes to untrusted clients.
- Dataset source metadata and rating classifications are not independently verified. Review rights and licenses before redistributing collected prompts or resulting datasets.
- The repository includes regression tests; native model, live provider and frontend compatibility need validation on the installed versions. This documentation does not certify those integrations as tested.

Dataset Manager GPU rewrites reserve the native worker between workflows instead of submitting a synthetic workflow. Ordinary workflows can be queued while the reservation is active and execute after release. Progress is reported in the modal, not on a workflow node. The reservation relies on the verified upstream PromptQueue worker boundary and fails closed if the required queue interface is unavailable.

LLM save jobs checkpoint successful prompts individually. Automatic retries use a larger token budget; failed rows remain retryable. Resume in Process → Saved rewrite jobs after interruption or restart. Incomplete datasets are labeled and withheld from calibration/processing until completed or explicitly finalized.

Process now has independent CPU and GPU modes: GPU rewrite receives the filtered selection directly without CPU cleaning. Review provides read-only filtered browsing, text search, sorting, pagination and metadata, including committed rows of incomplete rewrite sets.

The modal uses native HTML controls and scoped CSS in a shadow root, following ComfyUI theme colors without any external UI framework. Calibration and rewrite share one exclusive worker reservation. No synthetic workflow is submitted.

Calibration fits only the selected method (Ridge LoRA also exports its Ridge baseline); All exports all four standard keys. When the local reference solver matches the verified implementation, All shares FP64 decompositions and Ridge candidate scoring across paired variants after a runtime numerical parity test. Otherwise it uses local reference solvers. Each run saves a performance JSON beside the key files. No GPU math precision changes or persistent activation caches are introduced.

### Updating

Open Dataset Manager to check for updates. When an update is available, click Update and confirm; then click Restart ComfyUI (save workflows first), or restart manually and refresh the browser. Use the branch selector to switch between official branches with confirmation and an idle queue. The updater only supports clean Git checkouts of official branches with fast-forward updates and refuses to overwrite local changes. Restart is explicit and refuses active or queued workflows. Manual Git updates remain supported; specify the official remote and branch if the local branch has no upstream configured.

### Self-contained inference

Use Load CLIP → **Plato Key — Patch CLIP (Calibrator)** → CLIP Text Encode. Choose a key under `models/plato_keys/` and leave target architecture on Auto. The separate Load Plato Key, Patch CLIP, Encode, Apply, Compose and Compare nodes are also available under `conditioning/Plato Key Calibrator`. Their IDs use `pk_calibrator.*`. Replace old workflow nodes with these new nodes before removing the original extension. Existing key files do not need conversion. Do not remove any models or saved prompt data. The original extension is optional, not imported or discovered by this one. See [attribution and license](pk_calibration/THIRD_PARTY.md).

### Anima (experimental)

Select architecture `anima`, native Qwen3-0.6B as the target encoder (auto / stable_diffusion loader), and a plain single-stream Qwen source (e.g. Qwen3.5 using qwen_image). Leave both layer settings on Auto or Last, and leave concatenation off. The key maps raw-prompt final hidden states to 1024-dimensional pre-adapter Qwen states; the native Anima T5 tokenizer independently supplies token IDs and prompt weights. The diffusion model's original LLM adapter remains in place. Use Patch CLIP (Calibrator) followed by standard CLIP Text Encode, or Plato Key Encode (Calibrator). Bare Apply requires existing valid Anima T5 metadata. Direct tensor-only encode calls are intentionally unsupported because they lose T5 metadata. Textual inversion and multimodal input are not supported. Actual calibration quality and sampling require testing with native Anima weights.

See [MiniMax H3 video experimental calibration](docs/calibration.md#minimax-h3-video-experimental-text-only-h3-test-branch) for setup and validation.
