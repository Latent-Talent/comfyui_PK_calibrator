# Anima semantic distillation — experimental branch

## Phase 1: paired data and teacher benchmark
1. In Process choose GPU — LLM modification and the Anima — semantic prompt pairs preset. Use a capable local LLM; begin with temperature 0–0.3 and enough output tokens for the complete JSON. No cross-prompt history is used.
2. Preview several outputs before saving. The preservation-first semantic preset reorganizes prompts rather than summarizing them. It requires retention of all distinct visual details (including age, expression, mouth state, clothing layers, sleeves and small accessories), existing tags and prompt weights, and a silent completeness check. Shorter or longer outputs are acceptable only if no information or emphasis is lost. Ambiguity and conflicting specifications are preserved rather than guessed at. These are LLM instructions, not a guaranteed semantic validator. Successful unchanged prompts are retained as controls; failed fallback rows are excluded. New rewrite jobs use the revised preset; previously saved pairs and resumed jobs retain their original text/settings. For a clean comparison, generate a new dataset from the original prompts, not from previously enhanced outputs.
3. In Prepare add the processed datasets, enable Anima semantic pairs only, set total/validation, preview coverage and save. Start with 20–100 pairs for pipeline testing, then scale if teacher quality warrants it. Original prompts are globally deduplicated before splitting. Near-duplicate or identical teacher texts across splits are not automatically prevented; use independent held-out evaluation prompts.
4. The existing prompt library stores both texts; the benchmark tool can read a prepared dataset directly from `models/plato_prompt_sets` or an exported JSONL snapshot. A prepared pair row has prompt = original, semantic_pair = {format, original, enhanced, original_sha256, enhanced_sha256}, prepared_semantic_pair = true, and prepared_split. No schema migration is required.
5. Use the fixed-seed benchmark manifest generator below with a prepared semantic dataset. Keep the final independent test set out of training/validation. Compare native original vs native enhanced with identical checkpoint, sampler, steps, CFG, resolution, negative prompt, seed and LoRAs. Optionally run the same original through an existing Plato Key as a third baseline. Score attribute ownership, subject count, spatial relationships, style preservation, unwanted details and overall image quality separately.

```bash
python tools/anima_teacher_benchmark.py ~/ComfyUI/models/plato_prompt_sets --dataset "Anima semantic pilot" --output /tmp/anima-benchmark.jsonl --split validation --limit 20 --seeds 42 123
# Or use an existing exported snapshot:
# python tools/anima_teacher_benchmark.py /path/to/semantic.jsonl --output /tmp/anima-benchmark.jsonl --seeds 42 123
```

Each manifest row specifies original/enhanced variant, prompt, pair ID and seed. It is a reproducible test plan, not an image generation runner. Use the prompts in your native Anima workflow, blinded when practical. Record results before training. A teacher that fails to improve prompt adherence is not a useful target.

## Phase 2: pending
Cache frozen source and teacher hidden states. Extract the original Anima adapter without changing checkpoint weights. Compare native enhanced conditioning to enhanced Qwen states with original T5 queries (shared slots); test whether the latter actually improves generated images before training a residual. If successful, initialize from a normal Ridge key and train a low-rank residual through the frozen adapter using original-query-aligned outputs, with FP32 loss and regularization toward the baseline. If shared queries lose the teacher improvement, design a separate query/slot alignment method rather than matching unrelated positions. Adapter training, semantic key export, image generation and GPU validation are not implemented in phase 1.

## Phase 2a: shared query evaluation and cached adapter probe

The experimental **Anima Semantic Teacher Compare** node takes the native Anima Qwen3-0.6B CLIP, original prompt and enhanced prompt. Connect each of the three conditioning outputs to otherwise identical KSamplers using the same seed, latent, negative conditioning, sampler, steps, CFG and model. The third output uses enhanced Qwen states with original T5 IDs and weights; Anima applies its own adapter normally. Compare against an existing Plato Key on the original prompt separately. Do not use a patched CLIP as the native input. This node does not train or alter the diffusion model. Use the teacher manifest for a consistent set of prompts and seeds. It is not necessary to run all three samplers simultaneously.

### Offline conditioning cache

Run with ComfyUI idle or stopped; this separate Python process uses the same GPU and does not participate in the workflow reservation gate. Substitute actual model file paths and use the native nonquantized Anima diffusion checkpoint for adapter extraction. The script reads only the adapter weights from that checkpoint, strictly checks the layout and freezes them. It caches native original/enhanced Qwen hidden states, exact T5 IDs and weights, and optionally raw larger-encoder activations. The encoders load sequentially; adapter processing defaults to CPU FP32. For faster GPU BF16 adapter evaluation use `--adapter-device cuda --adapter-dtype bfloat16`.

```bash
cd ~/ComfyUI
.venv/bin/python custom_nodes/comfyui_PK_calibrator/tools/anima_conditioning_probe.py \
  models/plato_prompt_sets --dataset "Anima semantic pilot" \
  --comfy-root "$PWD" \
  --target /path/to/qwen3_06b.safetensors \
  --anima /path/to/anima.safetensors \
  --cache "$HOME/anima-semantic-cache" --split validation --limit 10
```

Optional: append `--source /path/to/large-qwen.safetensors --source-type qwen_image --key /path/to/anima-ridge.safetensors` to cache raw source states and compare the existing projection. Source/key compatibility (including exact checkpoint identity) must be verified by the operator. Do not use a normalized or multi-layer key. Cache files use atomic safetensors writes and signatures based on checkpoint paths, sizes, modification times and relevant code version/file identities, not full checkpoint content hashes. Remove the cache if replacing checkpoints without changing their timestamps. The report compares native original, shared-query teacher and optional baseline Plato output only on matching original T5 query positions, excluding zero padding; native enhanced outputs are also stored but are not compared token-by-token against mismatched query positions.

These metrics diagnose conditioning differences, not visual quality. Native vs enhanced vs shared-query image comparison is the gate for training. If shared-query images lose the teacher's improvements, do not fit a residual to that target; investigate query alignment. Adapter-aware residual training/export remains pending. Only native floating-point adapter layouts are supported, not quantized adapters or alternate expanded semantic connectors.

## Phase 2b: backend Benchmark tab
Open Dataset Manager → Benchmark on the anima branch. Choose a prepared semantic dataset, native Anima diffusion model, native Qwen3-0.6B CLIP and Qwen Image VAE. Select split, prompt count, image seeds, dimensions and sampler settings. Default settings are 768×768, 30 steps, CFG 4, Euler/simple, five validation pairs, one seed. Optional model-only LoRA and existing Anima Plato Key plus source encoder are supported. The baseline uses the same native negative conditioning as the other variants to isolate positive-conditioning differences.

Run benchmark creates fixed server-side workflows (not an uploaded arbitrary graph) using ComfyUI's native prompt queue, one pair/seed comparison at a time. Native original, native enhanced, shared T5 query and optional existing Plato Key outputs share the same seed, sampler and latent. Stop removes only a pending benchmark comparison or finishes the running comparison without interrupting other jobs. Completed images are stored in ComfyUI output/pk_anima_benchmark/<run-id>; run manifests and manual 1–5 adherence/quality scores are retained under the prompt library .anima_benchmarks folder. Closing the modal does not stop the job. A server restart interrupts unfinished runs; completed results remain browsable. Result images use the native /view endpoint. No automatic image-quality scoring is claimed. Do not delete output files if you want to retain gallery images. Semantic residual training remains unimplemented.

### Official model download
The Benchmark tab includes Download missing official Anima models. After explicit license/size confirmation it fetches only anima-base-v1.0.safetensors, qwen_3_06b_base.safetensors and qwen_image_vae.safetensors from circlestone-labs/Anima (about 5.6 GB total). Existing exact filenames in configured model folders, including nested folders, are reused by name (not rehashed). New downloads are streamed to temporary files, verified against pinned published SHA-256 values, and published without overwriting any existing file. The first writable configured category folder with enough space is used. Atomic publish requires hard-link support on that filesystem; otherwise download fails safely. Failed/cancelled partial files are removed; completed downloads remain installed. The model selectors refresh and select the official files after completion. No larger LLM, Plato Key, or optional LoRA is downloaded. The official non-commercial license applies. Model downloads and GPU benchmark execution have not yet been validated on a live server.
