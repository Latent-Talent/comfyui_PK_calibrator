# Calibration guide

[Back to README](../README.md) · [Dataset Manager](dataset-manager.md)

A Plato Key aligns representations from a source text encoder with the target text encoder expected by a diffusion model. The larger source encoder remains a separate model; calibration does not merge its entire weights into the smaller encoder or retrain the diffusion model. Better results are not guaranteed by parameter count alone: representation alignment, tokenizer compatibility, data coverage and downstream image evaluation matter.

## Model selection

Open Dataset Manager → **Calibrate**. It runs independently of workflows. The loader discovers local .safetensors checkpoints in registered text_encoders and clip folders.

- **Source:** replacement encoder, such as a larger compatible Qwen checkpoint.
- **Target:** original encoder for the diffusion model whose conditioning representation is expected.
- **Preset:** krea2 or moss_image. These govern architecture-specific calibration in local calibration engine.
- **Source CLIP type:** appropriate ComfyUI loader for the replacement model.
- **Target CLIP type:** auto to use the architecture default, or specify a compatible type.

Source and target must differ. The runner validates loader types against the installed ComfyUI. Quantization support depends on the native loader and local calibration compatibility.

For a first Krea 2 test, choose qwen_image for a compatible Qwen source, krea2, auto target type, ridge and automatic layer selection. Use an appropriate original Krea 2 text encoder as target.

## Quality

| Quality | Requested total | Validation |
| --- | ---: | ---: |
| quick test | 200 | 20 |
| production | 2,000 | 150 |
| extended | 10,000 | 500 |
| custom | num_prompts | val_prompts |

Validation is part of the total. Legacy legacy corpus sampling can return fewer prompts than requested; the legacy validation count may be capped. Prepared datasets override the quality preset, num_prompts and val_prompts with the saved counts.

## Prompt inputs

Choose one of the following:

| Input | Behavior |
| --- | --- |
| prompt_set = (none), no inline/file prompts | Built-in Hugging Face/domain corpus |
| custom_prompts | One prompt per line |
| prompts_file | Existing local TXT or JSONL file |
| prompt_set: collected or processed set | Materialized snapshot passed to local legacy sampler |
| prompt_set: prepared set | Prepared snapshot path with fixed counts and split |

Refresh prompt_set after creating or deleting sets. Do not combine a saved set with inline or file prompts.

Legacy custom/file/saved-set inputs normally replace the Hugging Face portion of legacy corpus sampling; built-in domain prompts remain included. Enable append_hf_prompts to prioritize domain and custom prompts and fill the remaining requested total with Hugging Face prompts. The target is the total budget, not an additional HF count. This option has no effect without custom/file prompts and is bypassed for prepared datasets.

Prepared calibration uses a subprocess wrapper that validates snapshot count, normalized uniqueness and validation-first ordering, substitutes the prepared corpus for the local gather function, and checks the validation count. This path is intended to use the exact selected corpus, with no automatic domain/HF additions. Local integration should be validated after upgrades. The Ridge LoRA residual fitting procedure additionally has token-level validation, distinct from independent held-out prompt or image evaluation.

## Calibration settings

| Setting | Default | Meaning |
| --- | --- | --- |
| source / target | Model discovery | Source and target encoder files |
| preset | krea2 | Architecture preset |
| source_clip_type | qwen_image if available | Source loader |
| quality | quick test | Prompt-count profile |
| method | ridge | Key selected for typed output |
| num_prompts | 2,000 | Custom total; 20–50,000 |
| val_prompts | 150 | Custom validation count; 1–5,000, also subject to actual total and validation cap |
| batch_size | 1 | Encoding batch; 1–32; higher may use more memory |
| max_length | 256 | Maximum encoding sequence length; 64–4,096 |
| save_dtype | fp16 | fp16, bf16 or fp32 output tensors |
| seed | 42 | Sampling/refinement seed |
| output_name | Blank | Safe output prefix; generated if omitted |
| source_layers | Blank | Auto or override hidden-state taps |
| target_layers | Blank | Auto or override target taps |
| concat_source_layers | Off | Concatenate compatible source taps; rejected for default Krea 2 |
| target_clip_type | auto | Target loader |
| cache_directory | Blank | Temporary calibration tensor storage; not a persistent cache |
| append_hf_prompts | Off | Legacy prompt-budget filling |
| prompt_set | (none) | Named library dataset |
| custom_prompts | Blank | Inline text |
| prompts_file | Blank | Local TXT/JSONL path |

Layer overrides accept blank/auto, last, an integer, or a JSON integer list. The default Krea 2 target uses 12 taps; if overriding the source without overriding the target, provide a 12-element list. Leave defaults unless there is a specific architectural reason to change them.

A larger max_length may capture more of long prompts but increases encoding costs. Batch size and scratch storage must fit the available resources. Prepared dataset counts do not override model, sequence length or fitting method.

## Fitting methods

Calibration fits and exports the selected closed-form key only. All explicitly fits and exports all four; Ridge LoRA exports its Ridge baseline plus the refined key.

| Method | Role |
| --- | --- |
| ridge | Regularized linear projection |
| ridge_norm | Normalized ridge variant |
| procrustes | Procrustes projection |
| procrustes_norm | Normalized Procrustes variant |
| all | Export all standard methods; Ridge is the selected result |
| ridge_lora | Ridge baseline plus trained low-rank residual merged into the ridge key |

The exact implementation and normalization are defined by local calibration engine. Ridge LoRA freezes both encoders and fits a low-rank correction to the ridge projection. Its separately saved residual factors are not a conventional diffusion-model LoRA. Use the merged ridge_lora Plato Key with compatible Calibrator nodes.

| Ridge LoRA setting | Default | Range |
| --- | --- | --- |
| lora_rank | 64 | 1–512 |
| lora_epochs | 3 | 1–50 |
| lora_lr | 0.0001 | 0.000001–0.01 |
| lora_batch | 256 | 16–4,096 |
| lora_device | auto | auto, cuda, cpu |

Higher rank/epochs can increase capacity, compute and memory; evaluate against held-out data. The residual report uses a token split of validation activations, not an independently sampled prompt-level benchmark. Compare rendered images, prompt adherence and failure modes before adopting a key.

## Calibration presets

The **Calibration presets** section offers built-in Quick test, Production, Extended and Ridge LoRA profiles. Built-ins change only their specified fitting/count settings, not model or dataset choices. Save current captures supported scalar form settings in browser localStorage under a name; apply or delete saved profiles from the same dialog. Presets exclude API keys and inline prompt text. They are browser-specific, not dataset-manager settings.

## Execution and outputs

The runner launches local calibration in a subprocess using the ComfyUI Python interpreter. It unloads cached models first, passes temporary directories through TMPDIR/TEMP/TMP, captures progress/logs and terminates the child on interruption. This is separate from the in-process LLM rewriting path.

Successful jobs publish a unique directory under models/plato_keys/<preset>/ with key files, metrics and calibration.log. Logs (including failed runs) are also retained under output/plato_calibration_logs/. Temporary scratch and staging directories are cleaned after the job. The Calibrate tab displays:

| Output | Description |
| --- | --- |
| key_path | Selected key path |
| report | Key summary and metrics |
| key_files | All exported method paths |
| calibration_log | Log file path |

Use the resulting key in the compatible local calibration engine workflow. The residual factor file is separate from the returned key list. Keep the matching source checkpoint and target architecture when deploying a key.

## Recommended evaluation

Start with a small known dataset. Compare the baseline target encoder and the replacement plus Plato Key using the same generation parameters and test prompts. Evaluate identity/attribute binding, composition, style, text, language and long prompts, as relevant to the application. Increase calibration set size only after verifying the model/loader and key work end to end. Numeric calibration metrics are useful diagnostics but do not substitute for image evaluation.

[Back to Dataset Manager](dataset-manager.md) · [Troubleshooting](troubleshooting.md)

Click Start calibration. The current workflow finishes first; the same worker reservation used by rewriting prevents any other Dataset Manager GPU job from running simultaneously. Progress, recent log lines, metrics and key paths appear in the modal; Cancel calibration is also visible in the sticky toolbar. Closing the modal leaves work running, and reopening restores the current job. Calibration is not resumable after a server restart; incomplete subprocess outputs are not published. Existing node-based workflows must remove the old calibration node. Use the Calibrator inference nodes to load/use the exported key.

### Performance optimization

Single-method runs use the original FP64 solver and avoid unrequested fits. All methods can reuse the same FP64 solution for normalized and unnormalized variants, preserving the upstream candidate order, scores, scaling, validation and export precision. Compatibility fingerprints and small CPU-reference parity tests gate this optimization; changed reference functions fall back to their original solvers. Paired weights spill to temporary job-local storage instead of retaining extra large FP64 matrices. A performance JSON file records elapsed time, encoder loading/encoding/unloading, statistics updates, fitting and validation. Nested times overlap. The subprocess and cancellation design remain unchanged. GPU/Ozaki math, alternative alpha-search ordering and persistent caches are not enabled.

The Calibrator provides its own direct Patch CLIP node and composable inference nodes. The local engine retains the compatible safetensors format. No other custom-node checkout is needed.

### FLUX.3 (experimental, text only)

Select FLUX.3 (text only), a plain native Qwen-family source (such as Qwen3.5 with qwen_image loader), and the native FLUX.3 Qwen3-VL-4B target with target loader Auto/flux3. Requires ComfyUI's native FLUX3 CLIPType. Eight independent taps [4,8,12,16,20,24,28,32], no layer normalization, full instruct prompt and padding to a multiple of 80 are used. Source taps scale from the target depth of 36; target taps cannot be changed. The maximum length is the unpadded formatted token count; increase it or use shorter prompts if exceeded. Both source and target use their native padding token and native encoder position behavior, with text byte-span alignment and up to eight sampled pad pairs per prompt. The mapped output has 20,480 features, no source attention mask and no pooled output. Cross-tokenizer sequence lengths may differ from the original target. Reference image/vision inputs and non-Qwen encoders are not implemented. Use the locally provided Patch CLIP node with a FLUX.3 key. Real GPU and image-quality validation remain required.


### MiniMax H3 Video (experimental, text only; h3-test branch)

This preset targets the native 50-layer Qwen3-VL-32B encoder for MiniMax H3 video, not p-H3-Image, MiniMax Music or reference-conditioned generation. It uses raw prompt text (no chat template, prompt weights, vision tokens or automatic prefix/suffix), the source's final transformer block before final normalization (stored as layer -1), and the native unnormalized 5120-dimensional last target state. The native empty prompt is captured separately from ordinary content; exact token sequences or common UTF-8 byte boundaries are aligned. No source/target models are trained.

Select:
- Architecture: MiniMax H3 Video (text only)
- Source: plain native Qwen-family encoder supported by your installed ComfyUI (e.g. Qwen3.5-27B, source loader qwen_image); newer checkpoint families require native loader compatibility.
- Target: native H3 Qwen3-VL-32B truncated to 50 layers; target loader Auto or minimax.
- Source and target layers: Auto. Explicit Last is accepted; H3 source Last means final block before final normalization. Concatenation off.
- Batch size: 1 (required for this experimental path, avoids synthetic right-padding).
- Method: Ridge. Start with 200 total prompts / 20 validation, max length 512, save dtype fp32. Long prompts are rejected rather than silently truncated; increase max length if needed. Use H3 video-specific prompts, including action, camera, sound and dialogue.

For inference use the same replacement checkpoint in Load CLIP, then **Plato Key — Patch CLIP (Calibrator)** (choose the H3 key; architecture Auto), then the native text-only H3 conditioning workflow. The separate Plato Key Encode node also supports text-only H3. The patched CLIP returns [1, sequence length, 5120] conditioning with CPU int64 modality tags set to 1 and no source attention mask or pooled output. Native H3 diffusion-side projection/refiner stays unchanged. Bare Apply and direct tensor-only encoding are deliberately rejected because they cannot verify the required text-only contract or return modality metadata. Do not attach reference latents downstream or use FL2VA/Ref2VA workflows: no image, video or audio reference calibration is implemented. Text-only generation of video and audio is the intended first test.

After a small calibration, compare native H3 text conditioning and the calibrated output for the same prompts. Check finite values, dimensions, sequence lengths, modality tags and held-out metrics. Then render paired baseline/replacement videos with identical seeds/settings. Evaluate motion, identity, camera, scene consistency, and speech/audio adherence. Native model/GPU integration and quality have not been verified by this branch's unit tests. Do not assume the replacement outperforms the original 32B encoder.


#### H3 activation parity and diagnostics

H3 calibration now reads source and target activations through the native public CLIP scheduled encoding API, rather than the generic low-level batch forward path. Scratch activations use float32 (roughly twice the disk footprint of the other presets' float16 scratch), are checked for finite values, and are removed when calibration exits. The target's actual native modality tags and dimensions are verified for every prompt. Source and target tokenizers must decode the same text; cross-tokenizer pairs additionally require matching decoded prefixes at the aligned positions. Both source and target alignment coverage are logged. Empty conditioning is checked against each encoder's native single pad token. The requested validation count is preserved rather than silently capped to 10%.

Run a native smoke/quality comparison with the supplied diagnostic utility after calibration (stop the ComfyUI server first to avoid concurrent GPU/RAM use):

```bash
cd ~/ComfyUI/custom_nodes/comfyui_PK_calibrator
~/ComfyUI/.venv/bin/python h3_diagnostics.py --comfy ~/ComfyUI \
  --source /absolute/path/to/replacement.safetensors \
  --target /absolute/path/to/native_h3_encoder.safetensors \
  --key /absolute/path/to/h3_ridge.safetensors \
  --output ~/h3_diagnostics.json
```

Omit --key to check native target/source encoding and token alignment before calibration. The diagnostic loads models sequentially, includes empty conditioning, tests both scheduled and dictionary-returning patched CLIP paths if a key is supplied, and reports aligned token cosine, relative L2, RMS ratio, shape and coverage. Use --prompts-file for separate held-out TXT prompts (one per line, not used for training). These metrics are diagnostics, not a video-quality score. Checkpoint paths are explicit; the utility does not download models. The test does not start video diffusion or require a running ComfyUI server.


#### H3 native anchor preservation and independent references

New H3 keys store two FP32 vectors: `h3_sink` (first-token mean measured on the training split) and `h3_empty` (exact empty-prompt conditioning). The first token and empty prompt are excluded from regression and content metrics. The sink is checked against held-out prompts and calibration fails if the native target is not sufficiently stable (minimum cosine 0.99, maximum relative L2 0.15). At inference the sink replaces position zero rather than adding a token; empty conditioning uses its own captured vector. Older experimental H3 keys must be recalibrated. These anchors are deliberately not modified by contrast, scale, or RMS options. Key composition is disabled for H3.

Independent implementation references (no runtime dependency):
- https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders
- https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3/blob/main/metrics_v3_ridge.json
- https://github.com/nicolab28/ComfyUI-ClipProj

The published Qwen3.8-27B direct-Ridge comparison favors layer -1 over -2 (mean cosine 0.8994 vs 0.8188). This supports the existing final unnormalized source block choice. Their dataset contains 20,029 prompts; our quick test is for integration, not equivalent quality. Their published metrics include a different token distribution and cannot be directly compared to our content-only scores. For speech, use diverse dialogue, languages and multi-shot prompts. Their separate trained text-encoder LoRA/vision adapters and precomputed 32B targets are not interchangeable with our local linear projection keys and are not implemented here.

Run unit tests with `python -m unittest discover -s tests -p test_minimax_h3.py` inside the ComfyUI venv from the repository root. The native diagnostic includes both overall and content-only metrics so a large sink cannot disguise weak ordinary token mapping.

#### H3 video prompt corpus

H3 no longer adds image-generation domain prompts. Prepared snapshots keep their exact membership and validation split. Other explicit text files or saved sets are sampled without replacement, with no external additions unless mixing is selected. With no prompt set/file, the default streams the text-only `Alissonerdx/PlatosKey-H3-Calibration-Dataset` / `text_multilingual_50k` subset, filters reference-edit rows and reference placeholders, deduplicates, and samples across languages. Review its MiniMax H3 community license before using it. No images or precomputed teacher activations are downloaded by this path. Select an existing local set to stay offline. H3 quick-test/production profiles use a 1024-token cap and FP32 export; they do not guarantee every prompt fits, and overlong prompts still fail explicitly. The linked project's precomputed-target calibration is a separate method and is not imported.
