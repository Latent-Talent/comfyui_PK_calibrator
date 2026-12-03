# Anima semantic distillation — experimental branch

## Phase 1: paired data and teacher benchmark
1. In Process choose GPU — LLM modification and the Anima — semantic prompt pairs preset. Use a capable local LLM; begin with temperature 0–0.3 and enough output tokens for the complete JSON. No cross-prompt history is used.
2. Preview several outputs before saving. Check subjects, counts, attribute ownership, spatial relations, tags and weights for unintended changes. Successful unchanged prompts are retained as controls; failed fallback rows are excluded.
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
