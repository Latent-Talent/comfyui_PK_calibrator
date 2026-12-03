# Calibration guide

[Back to README](../README.md) · [Dataset Manager](dataset-manager.md)

A Plato Key aligns representations from a source text encoder with the target text encoder expected by a diffusion model. The larger source encoder remains a separate model; calibration does not merge its entire weights into the smaller encoder or retrain the diffusion model. Better results are not guaranteed by parameter count alone: representation alignment, tokenizer compatibility, data coverage and downstream image evaluation matter.

## Model selection

Open Dataset Manager → **Calibrate**. It runs independently of workflows. The loader discovers local .safetensors checkpoints in registered text_encoders and clip folders.

- **Source:** replacement encoder, such as a larger compatible Qwen checkpoint.
- **Target:** original encoder for the diffusion model whose conditioning representation is expected.
- **Preset:** krea2 or moss_image. These govern architecture-specific calibration in upstream PlatoKeys.
- **Source CLIP type:** appropriate ComfyUI loader for the replacement model.
- **Target CLIP type:** auto to use the architecture default, or specify a compatible type.

Source and target must differ. The runner validates loader types against the installed ComfyUI. Quantization support depends on the native loader and upstream calibration compatibility.

For a first Krea 2 test, choose qwen_image for a compatible Qwen source, krea2, auto target type, ridge and automatic layer selection. Use an appropriate original Krea 2 text encoder as target.

## Quality

| Quality | Requested total | Validation |
| --- | ---: | ---: |
| quick test | 200 | 20 |
| production | 2,000 | 150 |
| extended | 10,000 | 500 |
| custom | num_prompts | val_prompts |

Validation is part of the total. Legacy upstream sampling can return fewer prompts than requested; the upstream validation count may be capped. Prepared datasets override the quality preset, num_prompts and val_prompts with the saved counts.

## Prompt inputs

Choose one of the following:

| Input | Behavior |
| --- | --- |
| prompt_set = (none), no inline/file prompts | Upstream Hugging Face/domain corpus |
| custom_prompts | One prompt per line |
| prompts_file | Existing local TXT or JSONL file |
| prompt_set: collected or processed set | Materialized snapshot passed to upstream legacy sampler |
| prompt_set: prepared set | Prepared snapshot path with fixed counts and split |

Refresh prompt_set after creating or deleting sets. Do not combine a saved set with inline or file prompts.

Legacy custom/file/saved-set inputs normally replace the Hugging Face portion of upstream sampling; built-in domain prompts remain included. Enable append_hf_prompts to prioritize domain and custom prompts and fill the remaining requested total with Hugging Face prompts. The target is the total budget, not an additional HF count. This option has no effect without custom/file prompts and is bypassed for prepared datasets.

Prepared calibration uses a subprocess wrapper that validates snapshot count, normalized uniqueness and validation-first ordering, substitutes the prepared corpus for the upstream gather function, and checks the validation count. This path is intended to use the exact selected corpus, with no automatic domain/HF additions. Upstream integration should be validated after upgrades. The Ridge LoRA residual fitting procedure additionally has token-level validation, distinct from independent held-out prompt or image evaluation.

## Calibration settings

| Setting | Default | Meaning |
| --- | --- | --- |
| source / target | Model discovery | Source and target encoder files |
| preset | krea2 | Architecture preset |
| source_clip_type | qwen_image if available | Source loader |
| quality | quick test | Prompt-count profile |
| method | ridge | Key selected for typed output |
| num_prompts | 2,000 | Custom total; 20–50,000 |
| val_prompts | 150 | Custom validation count; 1–5,000, also subject to actual total and upstream cap |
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

Standard calibration exports all four closed-form keys regardless of selected return method.

| Method | Role |
| --- | --- |
| ridge | Regularized linear projection |
| ridge_norm | Normalized ridge variant |
| procrustes | Procrustes projection |
| procrustes_norm | Normalized Procrustes variant |
| all | Export standard methods; return ridge |
| ridge_lora | Standard methods plus trained low-rank residual merged into the ridge key |

The exact implementation and normalization are defined by upstream PlatoKeys. Ridge LoRA freezes both encoders and fits a low-rank correction to the ridge projection. Its separately saved residual factors are not a conventional diffusion-model LoRA. Use the merged ridge_lora Plato Key with compatible upstream nodes.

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

By default, calibration executes an isolated instance of the upstream calibration module inside the ComfyUI server on the reserved worker. Its real source and target CLIP model patchers enter native model management as they load. This enables loaded-model monitoring, including aimdo residency. Temporary directories and calibration-specific hooks are scoped to the operation. Advanced → Execution mode → Isolated subprocess uses the original process-based runner, with independent memory accounting and forceful subprocess termination. Both modes preserve the key fitting engine and output layout. Native cancellation is cooperative, and a long noninterruptible GPU or linear-algebra operation may need to finish before release.

Successful jobs publish a unique directory under models/plato_keys/<preset>/ with key files, metrics and calibration.log. Logs (including failed runs) are also retained under output/plato_calibration_logs/. Temporary scratch and staging directories are cleaned after the job. The Calibrate tab displays:

| Output | Description |
| --- | --- |
| key_path | Selected key path |
| report | Key summary and metrics |
| key_files | All exported method paths |
| calibration_log | Log file path |

Use the resulting key in the compatible upstream PlatoKeys workflow. The residual factor file is separate from the returned key list. Keep the matching source checkpoint and target architecture when deploying a key.

## Recommended evaluation

Start with a small known dataset. Compare the baseline target encoder and the replacement plus Plato Key using the same generation parameters and test prompts. Evaluate identity/attribute binding, composition, style, text, language and long prompts, as relevant to the application. Increase calibration set size only after verifying the model/loader and key work end to end. Numeric calibration metrics are useful diagnostics but do not substitute for image evaluation.

[Back to Dataset Manager](dataset-manager.md) · [Troubleshooting](troubleshooting.md)

Click Start calibration. The current workflow finishes first; the same worker reservation used by rewriting prevents any other Dataset Manager GPU job from running simultaneously. Progress, recent log lines, metrics and key paths appear in the modal; Cancel calibration is also visible in the sticky toolbar. Closing the modal leaves work running, and reopening restores the current job. Calibration is not resumable after a server restart; incomplete subprocess outputs are not published. Existing node-based workflows must remove the old calibration node. Use the upstream inference nodes to load/use the exported key.

### Memory monitoring

Native mode exposes actual loaded encoders to monitors reading ComfyUI current_loaded_models. The source and target are encoded sequentially; do not expect both to remain loaded. Fitting statistics, activations and residual tensors are not individual registered model weights and may still count as other memory. Some monitors display the model class rather than the checkpoint filename. The Kijai MemoryVisualization direct unload and watermark endpoints are blocked while a Dataset Manager worker reservation is active; avoid other external unload controls until the operation finishes. Isolated mode is available if your upstream version or native environment is incompatible.
