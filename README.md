# ComfyUI PK Calibrator

Unified local-model Plato Key calibration node for Krea 2 and MOSS-Image. Requires [ComfyUI-PlatoKeys](https://github.com/Nynxz/ComfyUI-PlatoKeys) and a recent ComfyUI supporting the V3 node API.

## Install

```bash
cd ~/ComfyUI/custom_nodes
git clone https://github.com/Latent-Talent/comfyui_PK_calibrator.git
```

Install upstream if not already installed:

```bash
git clone https://github.com/Nynxz/ComfyUI-PlatoKeys.git
~/ComfyUI/.venv/bin/python -m pip install datasets
```

Move the old ComfyUI-PlatoKeys-Calibrator and ComfyUI-PlatoKey-Calibrator extension folders outside custom_nodes before restarting. Do not remove the upstream ComfyUI-PlatoKeys folder or your models/plato_keys directory.

## Usage

Search for **Calibrate Plato Key (Local Models)**. This is an output node that can run by itself. Select source and target text encoders from the registered model folders. For Qwen3.8-27B to Krea 2 select qwen_image as the source CLIP type, krea2 preset, auto target type, quick test, ridge, and leave the layer overrides blank. Switch to production after testing. Quantized source checkpoint support depends on the installed ComfyUI loader.

The four upstream closed-form projections are exported in every standard calibration. The method widget selects the returned key; all returns ridge as its typed output. ridge_lora additionally trains a low-rank residual over the ridge projection with both encoders frozen. The merged ridge_lora key is directly usable by upstream nodes; the separate residual factors are not a conventional model LoRA. The residual validation split is token-level, not an independent prompt-level test, so assess actual generated images separately.

Quality presets: quick test 200/20, production 2000/150, extended 10000/500, custom manual. Prompt counts are requested total/validation counts; upstream may supply fewer. Use inline prompts (one per line) or a local prompt file, not both. With `append_hf_prompts` disabled (default), custom prompts replace the Hugging Face dataset; built-in domain prompts are still included. Enable `append_hf_prompts` to retain built-in and custom prompts first, then stream Hugging Face prompts to fill the remaining unique prompt budget. The selected quality preset (or `num_prompts` in custom quality) remains the total cap, not an additional Hugging Face count. If built-in and custom prompts already fill the budget, Hugging Face is not accessed. Duplicates and unavailable datasets may result in fewer prompts; the calibration log reports the actual counts. With no custom prompts or file, this switch has no effect. The scratch directory can be set to a large storage drive. The script uses the same Python interpreter as ComfyUI and unloads cached models before starting. Cancellation terminates the child process. Failed jobs retain logs under output/plato_calibration_logs; successful jobs publish unique directories under models/plato_keys.

The extension registers one calibration node (`plato_keys.CalibrateLocal`). Workflows using the removed `PlatoKeyCalibrator` legacy node must replace it with Calibrate Plato Key (Local Models).

## Prompt Collector

Open **Dataset Manager** from the Plato Keys application menu, sidebar icon, or Calibrate Plato Key (Local Models) node. Enter a set name, Civitai base model (default Krea 2), unique prompt target, sort, time period, and content ratings. Provide a Civitai API key in the modal or set CIVITAI_API_KEY in ComfyUI's server environment. Click Save API key, or start a Civitai collection with a new key, to persist it on the server in `~/.config/comfyui_pk_calibrator/<installation-id>/civitai.key` (or XDG_CONFIG_HOME / Windows APPDATA), outside ComfyUI-served directories. Leave the input blank to reuse it. Clear saved API key removes the stored file; an environment key remains usable if configured. Credential priority is explicit input, saved key, then CIVITAI_API_KEY. The server never returns the saved key to the browser; the file is plaintext with owner-only POSIX permissions, not encrypted. No key is stored in workflows, browser storage, the prompt database or collection logs. Other settings remain in page memory. Treat the ComfyUI server as trusted: anyone with access to the collector can use or replace its stored credential. Use a trusted local connection or authenticated HTTPS for remote access.

The collector uses Civitai's official image metadata API, with a selectable content-rating mask (PG, PG-13, R, X, XXX), and downloads no images. PG is selected by default; select any combination. Civitai account, regional and API restrictions still apply. Blocked and unknown ratings are rejected. Precise numeric ratings are saved with the prompt metadata. It follows cursors, retries transient rate limits, skips missing metadata, deduplicates normalized prompts, and saves the original positive prompt alongside source ID, model, and reaction counts. Collection runs outside the generation queue; closing the modal does not stop it. Reopen it to view progress or cancel. Cancelled/failed jobs do not publish a set. A nonempty shortfall can be saved if the API is exhausted or the page limit is reached.

Saved sets live in the local SQLite library under `models/plato_prompt_sets/`; JSONL exports are generated for calibration. In **Calibrate Plato Key (Local Models)**, refresh the `prompt_set` dropdown and choose the named set. Leave `custom_prompts` and `prompts_file` blank when using a saved set. The existing quality/total prompt budget and `append_hf_prompts` behavior still apply. Select (none) to return to manual/Hugging Face collection. Review dataset reuse rights before redistribution.

## Processing and presets

The collector modal has Collect, Process and Prepare tabs. Process can merge saved sets and import a small TXT/JSONL file, normalize whitespace, remove explicit model invocation tags, filter by word length, deduplicate exactly or with approximate lexical SimHash/Jaccard, balance length buckets, and prefer popular representatives. Analyze previews before/after statistics; Process and save creates a new SQLite dataset and a processing report without editing inputs. Built-in processing presets are Clean, Diverse, and Popular + diverse. Output count 0 keeps all surviving prompts; max words 0 disables that bound. Word statistics are not actual tokenizer counts. Approximate near deduplication can miss similar prompts; semantic models, language classification, persistent activations and fitting caches are not implemented yet.

Calibration Presets on the node applies built-in quick test, production, extended or ridge LoRA profiles, or saves named scalar widget settings in local browser storage. Built-ins do not change the selected models or datasets; API keys and custom prompt text are never included. Existing node ID, widget ordering and outputs are retained; loader type, batch size and max length use the native advanced widget flag. Browser/frontend support determines how advanced widgets are displayed.

## Updating

```bash
cd ~/ComfyUI/custom_nodes/comfyui_PK_calibrator
git pull
```

Restart ComfyUI. GPU calibration and integration with quantized checkpoints require local validation.

## Application-wide prompt library

Open Plato Keys → Dataset Manager from the application menu, the Dataset Manager sidebar icon (opens the modal directly), or the calibrator link. All access points open the same modal and share page-session settings. The SQLite database lives in `models/plato_prompt_sets/library.sqlite3`. It stores immutable exact prompt text, dataset membership, source/model/rating metadata, and processing reports. Existing root JSONL files are imported by name without modification; invalid imports are counted in the library summary. New collections and processed sets are stored in SQLite. Selecting a dataset for calibration materializes a compatible JSONL snapshot under `.exports/`. The database is the source of truth; retain it (with a proper SQLite backup) when moving installations. GPU/vector caching is not included yet. The Prepare tab builds deterministic snapshots as described below.

## Import Hugging Face datasets

In Dataset Manager → Collect choose Hugging Face as the collection source. Select one of the four upstream PlatoKeys public text datasets: PartiPrompts, MS COCO captions, Stable Diffusion Prompts or Stable Diffusion Prompts 2.47M. Specify a new set name, requested unique prompt count (up to 50,000), shuffle seed, optional shuffled-stream offset and character limits. The import streams through the `datasets` package already used by upstream (install it in ComfyUI's Python environment if missing). It preserves original prompt text, repository/split, stream position, seed, and selected source category metadata. Unrated prompts remain unrated. No image URLs are fetched as images, and no Hugging Face API key is required for these public sources. Completed imports are available in Process and the calibrator dropdown. Use the next offset with the same seed and dataset for another batch; the stream order is not guaranteed across upstream revisions. Exact text is deduplicated in SQLite across sets; normalized duplicates are skipped within each import. Cancelled imports publish nothing; cancellation may wait for an in-flight network read. Existing calibration-time Hugging Face behavior is unchanged.

## Prepare calibration datasets

Dataset Manager now has a keyboard-accessible Collect / Process / Prepare tab bar. Prepare selects named library sets with relative weights, filters word lengths and ratings, removes normalized duplicates globally, and samples reproducibly with optional word-length balancing and popularity. Preview reports actual versus requested source quotas, lexical vocabulary coverage and split counts. Save requires the requested quotas to be satisfied; overlaps can cause shortfalls, so adjust weights or total. Validation is limited to 10% of total by the upstream calibrator. Prepared snapshots are immutable SQLite datasets with validation rows first, followed by training rows. Choosing a prepared set in the calibrator automatically uses its exact count and validation split, bypasses quality prompt-count presets and upstream domain/HF additions, and retains the selected fitting method. Older collected/processed sets keep previous sampling behavior. No semantic optimization, domain prompt injection, or persistent activation caching is implemented in Prepare yet.

Hover over settings in Collect, Process and Prepare for context-specific help, including defaults, sampling behavior, limits and how prepared datasets affect calibration. The calibration node also provides native ComfyUI input tooltips. No dataset or workflow values are changed by the help text.

The sidebar icon uses ComfyUI's `onToggle` callback to open the existing Dataset Manager modal without activating a sidebar. Older frontends use a best-effort fallback through their sidebar toggle command.

Processing reads saved datasets directly from SQLite. JSONL imports use actual LF/CRLF record boundaries and report invalid line numbers; calibration exports escape Unicode separators. Collection status distinguishes providers and preserves rejected-start errors until another attempt or provider change. Existing datasets do not need to be collected again.

### Delete saved sets

Use Delete next to a set in Collect → Saved prompt sets, then confirm. Deletion transactionally removes the set, its memberships and any of its prompt texts not referenced by another set. Other collected, processed and prepared sets remain independent. The name becomes available for reuse, and Process/Prepare lists refresh. Refresh the node's prompt_set dropdown and select another set in workflows referencing a deleted name. Legacy JSONL originals, old report sidecars and generated calibration exports are retained on disk to avoid deleting backups or disrupting in-flight reads; a database tombstone prevents automatic reimport of a deleted legacy filename. Rename a legacy JSONL file to a new set name if you intentionally want to import it again. Deletion is not an undoable operation in the UI and does not guarantee physical erasure or immediate SQLite disk-space reclamation.

### LLM prompt modification

In Process, enable Modify prompts using a local LLM, choose a native text-generation-capable checkpoint, its CLIP type and device, then enter an edit instruction. CPU cleanup and sampling run first; Analyze / preview rewrites the configured sample without saving, while Process and save rewrites all surviving rows into a new set. Generation uses a private internal output node and native CLIPLoader on the ComfyUI queue. The selected model is reused within the job. Previous processed prompts (0–20, default 0) adds recent successful rewritten texts as reference context, capped at 12,000 serialized characters and reset per job. It helps vary edits but does not guarantee global diversity. Invalid output aborts by default or can retain the original. Cancellation does not publish partial datasets. Modified texts retain original provenance but source ratings/popularity are not inherited as current ratings. Model support depends on the installed ComfyUI native generation implementation; no external API or custom workflow is required. Large jobs occupy the normal queue; no persistent resume support yet.

### Filter and select processing inputs

Process → Prompt selection discovers fields in selected sets and optional imports. Add AND-combined metadata rules for source, dataset kind, base model, rating bits, word/character counts, Hugging Face fields and saved popularity metadata. Missing values never match comparisons; use missing explicitly. Selection modes: all matching, seeded random sample without replacement, or 1-based range after filtering (stable order: sorted set names then membership ordinal, imports last). First N is range starting at 1. CPU cleanup follows selection and can reduce count; optional CPU output count, balancing and popularity can further change membership/order. Live input/match/selected counts do not run near deduplication. Count after CPU processing computes the exact remaining count on demand. LLM mode changes the action labels and only submits surviving rows to native generation with normal ComfyUI GPU/device management. CPU mode still works without a model. Both save scope, filters and stage counts with the output report. Existing sets remain unchanged. Input limit remains 50,000 records / 64 MiB. Metadata discovery is bounded (100 fields, 100 suggested values each); rules can accept typed values. Semantic filters and persistent job resumption are not included.

Rating filters display named categories (PG, PG-13, R, X, XXX), with counts and combined classifications when present. The rated/unrated operators handle missing or invalid metadata explicitly. Exact rating matching retains the underlying stored bitmask; no database migration is needed.
