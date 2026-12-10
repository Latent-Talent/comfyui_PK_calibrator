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


## Native Qwen4 donor: Krea2 and MOSS-Image

Update both this extension and ComfyUI-Native-LLM-API (qwen4-dev, PK
hidden-state session interface). In the calibration modal choose the exact
native converted Qwen4 checkpoint you intend to run, source CLIP type
`qwen_image`, and either `krea2` or `moss_image` as the target preset.
Use the native target checkpoint: Qwen3-VL-4B for Krea2, Qwen3.5-9B for
MOSS-Image. Set target type Auto; current ComfyUI uses its native MOSS
loader. Select a prepared image-prompt dataset, Ridge or Ridge Norm,
batch size 1, and automatic layers. Start with quick test before a
production run. Krea2 maps 12 independent Qwen4 taps to 12 target taps;
MOSS uses the final learned Qwen4 mixer and one target layer.
The source worker explicitly loads the installed native Qwen4 backend
without starting the API server. It keeps the donor admitted across
prompts, encodes one unpadded prompt at a time, and uses the existing
sparse PLE path. Native BF16 activations are cached without FP16 rounding.
Qwen4 uses the raw target chat template and byte-boundary alignment, not
a second LLM chat template or H3's published forced segmentation. Source
and target sequence lengths can differ at inference. Qwen4 intermediate
taps use residual-stream means; final tap uses its learned mixer, without
additional layer normalization. Metadata records this feature contract
and a sampled checkpoint fingerprint (not a full-file cryptographic hash).
Use the same Qwen4 checkpoint with the existing **Patch CLIP (Plato Key)**
or **Plato Key Encode** node. The native bridge uses identical features
and template/prefix processing at inference and returns Krea2 30720-wide
or MOSS 4096-wide text conditioning. No H3 LoRA or PK is involved.
Image/video inputs, scheduled CLIP hooks and other target presets are
not supported by this Qwen4 bridge. Real-checkpoint parity, metrics and
generated-image quality require local GPU validation.


### Worker compatibility

Calibration and LLM rewriting share an exclusive native worker
reservation. On newer asynchronous ComfyUI builds the reservation
notifies the queue's worker-installed on_change callback as well as
the legacy condition variable. A pending reservation waits for every
in-flight workflow (including suspended async nodes) to finish, and
prevents new workflows from starting until it completes or is cancelled.
The idle waiting message distinguishes worker acquisition from actual
running workflows. No synthetic workflow or history entry is created.


### Automatic GPU fitting (Krea2 and MOSS-Image)

After both native encoder passes, the worker unloads the target and
automatically admits CUDA covariance accumulators if the estimated peak
plus 512 MiB safety reserve fits. The join groups up to roughly 2048
aligned tokens (or 32 prompts) independently of encoder batch size.
Centered batch products use IEEE FP32 GEMM, with FP64 raw-moment
reconstruction and accumulation. First-batch sampled FP64 parity checks
and pre-commit OOM fallback protect each layer; fallback continues using
CPU FP64 from the already accumulated moments. The completed statistics
return to CPU before fitting. CPU FP64 eigendecomposition/SVD and final
ridge solve remain unchanged; CUDA scores the ridge alpha grid in the
eigenbasis, then the best two and near-tied candidates are rescored in
FP64, with full reference fallback on score disagreement. Final metrics
use CUDA FP32 when memory permits, otherwise CPU. This is mixed-precision
calibration, not bit-identical to the original FP64 covariance and
candidate sweep. Actual key quality and performance need local testing.
The console reports `[stats progress]` and per-layer fit timings; the modal
shows progress during both stages. No environment variables or settings
changes are required.

### Native Qwen4 CLIP routing

Update both extensions together. Krea2/MOSS keys use the native CLIP adapter
registration interface rather than instance-level method replacement. The
adapter is preserved when the native CLIP is cloned, and unpatched CLIP
instances remain available for the LLM API. Connect the **output** of
**Plato Key — Patch CLIP (Calibrator)** to every downstream CLIPTextEncode
node, or use **Plato Key Encode (Calibrator)** directly. An unpatched Qwen4
CLIP cannot produce Krea2/MOSS conditioning by itself. Previously calibrated
keys with the same donor feature contract do not require recalibration.

### Ridge + residual LoRA recording and recovery

The aligned training batches are recorded independently of covariance
accumulation, preserving the actual cached BF16/FP16 dtype. Both GPU and
CPU statistics (including fallback) use the same recording callback.
Before fitting, each layer's recorded token count must equal its training
statistics token count. If the optional refinement subprocess fails after
exporting a valid ridge key, the runner preserves only that completed key,
metrics and log in a separate `_ridge_recovered` folder; the job still
reports failure rather than claiming that LoRA completed. Explicit
cancellation does not publish a partial job. Earlier failed runs already
cleaned up by the previous runner cannot be recovered by this change.
