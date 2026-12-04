# Dataset Manager

[Back to README](../README.md) · [Calibration](calibration.md) · [Troubleshooting](troubleshooting.md)

The Dataset Manager separates acquiring data, modifying data and selecting the final calibration corpus. Open it directly from the database sidebar icon, the Plato Keys application menu or the calibrator's link. Each opens the same modal. Current ComfyUI frontends use the native sidebar onToggle callback; older frontends have a compatibility fallback.

The Collect / Process / Review / Prepare / Calibrate tabs preserve their controls while switching between tabs. Settings are retained in browser page memory when closing and reopening the modal, but generally reset on page reload. Saved sets persist on the server. Hover over a setting or its label for help.

| Tab | Purpose | Execution |
| --- | --- | --- |
| Collect | Acquire and store source prompts | Network streaming, outside generation queue |
| Process | Filter, sample, clean and optionally rewrite | CPU; exclusive native worker reservation for LLM editing |
| Prepare | Build a reproducible calibration snapshot | CPU |

## 1. Collect

### Civitai

Uses the public image metadata API on the selected Civitai host. No image files are downloaded. Only the positive prompt and selected metadata are retained.

| Setting | Meaning |
| --- | --- |
| Collection source | Civitai or Hugging Face |
| Set name | Unique name, 1–80 characters; starts with a letter or number, permits spaces, underscores, dots and hyphens |
| Source | civitai.red (default) or civitai.com |
| Base model | Civitai model identifier, default Krea 2; not a local checkpoint path |
| Unique prompt target | 1–10,000, default 2,000 |
| Sort | Most Reactions (default), Most Collected, Most Comments, Newest or Random |
| Period | AllTime (default), Year, Month, Week or Day |
| Content ratings | Any combination of PG, PG-13, R, X and XXX; PG only by default |
| Civitai API key | Enter a new credential or leave blank to reuse a saved/environment key |

Click **Collect and save**. The collector follows API cursors, retries transient rate limits and server errors, skips missing/unmatched metadata, and excludes normalized duplicates within the job. Supported sorts, model identifiers, content access and response metadata depend on the provider. Unknown and blocked ratings are excluded. A completed job may contain fewer prompts than requested if the feed or scan limit is exhausted; check the actual count. A failed or cancelled job publishes no set.

### Credential management

Click **Save API key**, or start a collection with a new key, to persist it on the ComfyUI server. The key survives browser and server restarts. Credential precedence is explicit input, saved server key, then CIVITAI_API_KEY in the server environment. Clear saved API key removes the saved file, not the environment variable.

On Linux the key is stored at ~/.config/comfyui_pk_calibrator/<installation-id>/civitai.key, respecting XDG_CONFIG_HOME. On Windows it uses APPDATA or the home directory. The credential is plaintext, with owner-only POSIX file permissions, outside the normal served model/user directories. It is never returned to the browser or included in workflow files, browser storage, the prompt database or collection logs. Anyone with access to the collector can use or replace the configured key; secure remote access to ComfyUI.

### Hugging Face

The following public text datasets are supported:

| UI label | Repository | Text column |
| --- | --- | --- |
| PartiPrompts | [nateraw/parti-prompts](https://huggingface.co/datasets/nateraw/parti-prompts) | Prompt |
| MS COCO captions | [ChristophSchuhmann/MS_COCO_2017_URL_TEXT](https://huggingface.co/datasets/ChristophSchuhmann/MS_COCO_2017_URL_TEXT) | TEXT |
| Stable Diffusion Prompts | [Gustavosta/Stable-Diffusion-Prompts](https://huggingface.co/datasets/Gustavosta/Stable-Diffusion-Prompts) | Prompt |
| Stable Diffusion Prompts 2.47M | [FredZhang7/stable-diffusion-prompts-2.47M](https://huggingface.co/datasets/FredZhang7/stable-diffusion-prompts-2.47M) | text |

These are streamed through the datasets Python package, using the train split and a 512-record shuffle buffer. No Hugging Face API key is required for these public datasets.

| Setting | Default | Meaning |
| --- | --- | --- |
| Unique prompt target | 2,000 | Up to 50,000 per import |
| Shuffle seed | 42 | Reproducible stream order if the upstream data remains unchanged |
| Stream offset | 0 | Number of shuffled records to skip; not unique-prompt count; maximum 5,000,000 |
| Minimum characters | 10 | Minimum trimmed text length |
| Maximum characters | 1,200 | Maximum trimmed text length |

To import successive batches of a large source, choose a new set name for each batch, retain the dataset and seed, and use **Use last completed offset** when available or enter the returned next offset manually. The collector does not pin a dataset revision, so future upstream changes may alter the stream order. Skipping large offsets can take time. Source text, repository, split, seed, stream position and available category metadata are preserved; absent content ratings remain unknown.

Closing the modal does not stop an import. Reopen it to view progress or cancel. Hugging Face cancellation is cooperative and may wait for a network read. The collector supports one collection job per server at a time.

### Saved prompt sets

The saved list shows set names and counts. Refresh reloads the library from the server.

Use **Delete** next to a set, then confirm. The selected set and its memberships are removed transactionally. Texts still referenced by another set are retained, including those used in prepared datasets. Texts exclusive to the deleted set are removed from the database. The name is available for reuse. This is not an undoable operation in the UI. Workflows that reference the deleted name need an updated selection.

Legacy JSONL originals, old report sidecars and generated calibration exports are intentionally retained on disk. A deletion tombstone prevents an old JSONL filename from automatically reappearing in the database; rename that legacy file if intentionally reimporting it. Deletion is not secure physical erasure.

## 2. Process

Select one or more saved input sets. Optional TXT/JSONL import accepts a small local file (512 KiB browser limit). TXT is one prompt per line; JSONL supports string records and objects with prompt, Prompt, text or caption fields. Larger JSONL files can be placed in models/plato_prompt_sets/ for legacy import. Inputs are not edited.

The processing sequence is:

```text
Selected sets + optional import
        ↓
Metadata filters
        ↓
All / random / index-range selection
        ↓
CPU cleanup, deduplication and optional output sampling
        ↓
Optional native LLM modification
        ↓
New saved set + processing report
```

### Metadata filters

The rule builder discovers fields from the selected sets and optional import. Click **Add filter**, choose a field, operator and value. All rules must match (AND); arbitrary OR expressions are not supported.

Available fields depend on collected metadata:

| Group | Examples |
| --- | --- |
| Common | Source, input set, dataset kind, base model |
| Text statistics | Word count, character count |
| Ratings | Content rating, original content rating for rewrites |
| Civitai statistics | Available stats.* fields, such as likeCount, heartCount, collectCount |
| Hugging Face | Repository, split and available hf_metadata.* fields, e.g. category, challenge, language |
| LLM provenance | Changed by LLM, original source, original statistics where retained |

Text filters support equals, not equals, contains and not contains (case-insensitive); numeric fields support >=, <=, >, <. Exists and missing check field presence. Missing values never pass comparisons, even negative comparisons. Metadata discovery is capped at 100 fields and 100 suggested values per field; other supported values can be typed. Counts shown in suggestions describe the input pool, before other rules are applied.

**Content rating** uses a named dropdown (PG, PG-13, R, X, XXX) rather than numeric values. The operators are is, is not, is rated and is unrated. Combined classifications are displayed when present, e.g. X / XXX. Equality matches the exact stored classification, not a severity threshold or any-bit intersection. Unknown, absent or invalid ratings are treated as unrated. The original rating on a modified prompt is distinct from its current rating. To include multiple categories together, prepare separate filtered sets or use the multi-rating selector in Prepare.

### Prompt selection

| Mode | Visible settings | Behavior |
| --- | --- | --- |
| All matching prompts | None | Every metadata-matching row |
| Random sample | Prompt count, selection seed | Sample without replacement; same inputs and seed reproduce membership |
| Range by index | Start index (1-based), prompt count | Contiguous slice of the matching list |

First N is Range by index starting at 1. To process a later chunk, enter its starting position. The stable pre-cleanup order is sorted dataset name, then stored membership ordinal, with imported text last. Changing the selected sets or filters changes index positions. The default count for limited modes is 100; the default seed is 42. A request beyond available matches returns the available slice rather than duplicating prompts.

Live counts show input, matches and selected rows. Click **Count after CPU processing** for the exact surviving count without loading an LLM or saving. This is intentionally on demand because near deduplication can be expensive.

### CPU processing controls

| Setting | Effect |
| --- | --- |
| Normalize whitespace | Collapse whitespace; may alter formatting |
| Remove model invocation tags | Remove explicit LoRA, LyCORIS, embedding and hypernetwork tags |
| Exact deduplication | Keep one normalized case-folded prompt |
| Lexical near deduplication | Approximate SimHash candidate lookup followed by word-shingle Jaccard similarity |
| Near-duplicate similarity | 0.5–1.0, default 0.85; lower removes more similar wording |
| Minimum words | Default 1 |
| Maximum words | Default 0, unlimited |
| Output count | Default 0, all survivors; optional second limit after cleanup |
| Balance word lengths | Round-robin length buckets when reducing the output count |
| Prefer popular representatives | Favor available popularity stats for selection and duplicate representatives |
| Seed | CPU processing sampling seed, default 42; separate from selection seed |

Word counts are lexical estimates rather than model tokens. Empty or wordless prompts are removed, and outer whitespace is trimmed. Popularity and additional output sampling can change membership or ordering even when using an index range. To preserve the selected range as closely as possible, disable near deduplication, balancing and popularity and leave Output count at 0.

Built-in processing presets:

| Preset | Behavior |
| --- | --- |
| Clean | Normalize whitespace, remove model tags, exact deduplication |
| Diverse (default) | Clean plus lexical near deduplication and word-length balancing |
| Popular + diverse | Diverse plus popularity preference |
| Custom | Individually chosen settings |

**Analyze / preview** computes before/after vocabulary, duplicate counts, lengths, source/rating distributions and removed counts without saving. **Process and save** publishes a new named set with its report. Set a different output name from any existing dataset.

Processing supports at most 50 selected sets, 50,000 input records and 64 MiB of input. The input cap applies before filters/sampling.

## 3. Local LLM prompt modification

Enable **Modify prompts using a local LLM** in Process. The model and generation controls appear and the action buttons change to Preview rewritten prompts and Rewrite and save.

This stage edits each surviving prompt using ComfyUI's native CLIPLoader and TextGenerateV2, under an exclusive native-worker reservation between workflows. It does not call an external API or require the separate Native LLM API extension. The selected checkpoint must support native text generation, not just embedding extraction. The loader is reused for the job.

| Setting | Default / range | Effect |
| --- | --- | --- |
| LLM model | Installed local model | Choose a compatible text encoder checkpoint |
| CLIP type | qwen_image | Choose the type appropriate to that checkpoint |
| Device | default | Native ComfyUI device management; CPU available if supported |
| Modification instruction | User text | Edit to apply independently to each prompt; maximum 12,000 characters |
| Max output tokens | 512; 32–8,192 | Generation cap including JSON formatting; not context-window length |
| Temperature | 0.5; 0–2 | Zero uses greedy generation; higher allows more variation |
| LLM seed | 42 | Base seed offset by prompt index |
| Preview prompts | 5; 1–20 | Number of survivors to rewrite in a preview |
| Previous processed prompts | 0; 0–20 | Rolling history of successful rewrites, capped at 12,000 serialized characters |
| MTP | auto | Native speculative decoding when supported; off or 2–5 also offered |
| Automatic retries | 2; 0–5 | Increase token allowance and retry invalid output before applying failure policy |
| After retries fail | skip | Skip and continue, pause, or keep a flagged original; failed rows remain retryable |

Thinking is disabled. Native chat templating is enabled. Sampling uses top-k 40, top-p 0.95, min-p 0.05, repetition penalty 1.05 and presence penalty 0. These are currently fixed internal settings.

### Example: add accessories without rewriting the scene

1. Select a saved people-oriented dataset, filter if desired, and choose Random sample with a count of 100.
2. Enable LLM modification and select a compatible model and CLIP type.
3. Enter: **Add a different accessory to each person's outfit. Preserve all unrelated details. Leave prompts without people unchanged.**
4. Set Previous processed prompts to 5–10 if you want recent edits to inform variety.
5. Use Preview rewritten prompts and compare the results with the originals.
6. Enter a unique output set name and use Rewrite and save.

The instruction and history are deliberately separated in the model input:

```json
{
  "edit_instruction": "Add an accessory to each person's outfit.",
  "original_prompt": "A woman in a blue dress standing in a garden.",
  "previous_rewritten_prompts": [
    "A man in a suit wearing a silver watch.",
    "A woman in a red coat wearing a silk scarf."
  ]
}
```

The system message instructs the model to modify original_prompt only, treat the previous rewrites as reference data and preserve unrelated details. It must return one JSON object with a prompt string:

```json
{"prompt":"A woman in a blue dress wearing a pearl necklace, standing in a garden."}
```

If the edit does not apply, the model is instructed to return the original. Output JSON structure and length are validated, but semantic fidelity is not independently checked. History is reset for new jobs and restored from successful outputs on continuation, and older entries are omitted to fit the character budget. It encourages variety but does not guarantee globally unique edits. Preview and save are separate generation runs.

Changed rows record rewrite provenance and a hash of the pre-rewrite text. Source rating and popularity are moved to original metadata rather than treated as verified ratings/popularity of the new text. Unchanged rows retain their metadata. Prepared split labels are removed, so rewritten outputs should be prepared again.

The progress display tracks completed, changed and invalid rows. Cancellation pauses the persistent job and retains committed results. The current workflow finishes first, then Dataset Manager reserves the worker. Pending workflows remain queued and may be submitted while it runs. Dataset progress is shown only in the modal; no synthetic workflow or history entry is created. Cancellation or failure releases the reservation. Resume restores the saved input plan and recent successful outputs.

## 4. Prepare

Prepare creates the final, reproducible calibration snapshot. Select source sets, assign relative weights and choose size and filtering. Prepare does not modify prompt text or use an LLM.

| Setting | Default / range | Meaning |
| --- | --- | --- |
| Source weights | 1 each; 1–100 | Relative contribution of each selected set |
| Prepared dataset name | Required for saving | Unique name |
| Preparation preset | Balanced lengths | Random sample, Popular + balanced or Custom also available |
| Total prompts | 2,000; 20–50,000 | Includes validation |
| Validation prompts | 150 in UI | At least 1, at most floor(total / 10) |
| Seed | 42 | Reproducible per-set sampling and split |
| Minimum words | 1 | Lexical lower bound |
| Maximum words | 0 | No upper bound when zero |
| Balance word-length buckets | On | Interleave word-length buckets within each source |
| Prefer popular prompts | Off | Favor available popularity statistics |
| Content ratings | All five selected | A recorded combined rating must be fully allowed |
| Include unrated prompts | On | Independent control for unknown ratings |

Preparation accepts 1–50 source sets and at most 200,000 candidate memberships. It excludes globally duplicated normalized prompts. Relative weights are converted to integer quotas that sum to the total. The validation portion is apportioned by source and ordered before training rows in the saved snapshot.

### Example: mixed 2,000-prompt calibration set

| Source | Weight | Requested prompts |
| --- | ---: | ---: |
| Processed Civitai set | 60 | 1,200 |
| PartiPrompts | 15 | 300 |
| COCO captions | 10 | 200 |
| Custom or rewritten prompts | 15 | 300 |
| Total | 100 | 2,000 |

Set validation to 150, giving 1,850 training prompts and 150 validation prompts. This is an illustrative composition, not a proven optimum.

Click **Preview coverage**. The report shows eligible unique prompts, requested versus actual per-set quotas, split counts, vocabulary retention and length/rating/source distributions. These are lexical coverage measures; they do not establish semantic coverage or calibration quality.

If a source lacks enough distinct eligible prompts or overlaps another source, the requested composition may be infeasible. Reduce the total or adjust weights/filters. Saving requires all quotas and the requested validation count to be satisfied; the tool does not silently replace shortages with another source.

Click **Prepare dataset** to save. Select the named prepared set in the Calibrate tab. The intended calibration path preserves its exact membership and prompt-level split, bypassing automatic Hugging Face and domain prompt additions. See the [calibration guide](calibration.md) for the distinction between prepared and legacy inputs.

## Further reading

[Calibration guide](calibration.md) · [Architecture and storage](architecture.md) · [Troubleshooting](troubleshooting.md)

### Resuming a rewrite

Each successful result is saved immediately to the named SQLite dataset, with the fixed original input plan, ordinal and generation settings. New jobs retry invalid JSON twice by default (0–5 retries), increasing the output-token cap up to 8192 and varying the seed when sampling. After retries fail, Skip and continue (default) leaves that row unsaved and retryable; Pause job stops with saved progress; Keep original saves a marked fallback that can be replaced on resume. Preview remains unsaved. Process → Saved rewrite jobs lists interrupted and partial jobs even after a restart. Resume / retry failed uses the original settings and saved input snapshot, skips all successful rows, retries failures and restores rolling context. Finalize saved prompts explicitly closes an incomplete job and makes its saved subset available to Process, Prepare and Calibrate. An empty job cannot be finalized. Deletion of an active rewrite is blocked; deletion of a paused set also removes its continuation state. Previously unsaved results from older releases cannot be recovered.

While a rewrite is queued or running, the sticky toolbar directly below the modal tabs displays progress and **Pause processing** (saved job) or **Cancel preview** (unsaved preview). The same action is available next to the Process buttons. You can stop the job from any tab, without scrolling. Once stopping is requested the controls remain disabled until the worker stops; final database status updates are not interruptible.

## Independent processing modes and Review

Choose CPU or GPU at the top of Process. CPU performs cleaning and sampling; GPU only rewrites selected nonblank prompts, without CPU cleanup/deduplication. Both use metadata filters and subset selection, and save separate outputs. Existing resumable jobs retain their original input snapshot. Review is read-only: select saved sets (including incomplete jobs), apply metadata filters, search prompt text, sort and page through results. Expand Metadata or copy a prompt. Review does not load a model or modify datasets. Review streams memberships from up to 50 selected datasets in a consistent SQLite read snapshot; there is no aggregate 50,000-membership limit. The first available nonempty set is selected on first open. Clear filters or refresh to reset a review; errors appear in the results area.

Open the Calibrate tab after Prepare. The former workflow calibration node has been removed. See [Calibration guide](calibration.md).

The compact title, Close button and tabs remain outside the independently scrolling, clipped content area. Each tab retains its scroll position while switching tabs. Active GPU job controls stay directly below the tabs in the same sticky navigation area. Review has collapsible dataset and metadata filter sections and a separately scrollable results window; Previous/Next and match/page counts stay above that window. New pages reset the result scroll position without moving the entire modal.

Civitai collection optionally accepts a Search term. Only actual positive-prompt text containing the literal phrase (case-insensitive, whitespace-normalized) is saved. Blank preserves the original collection behavior. The public images endpoint has no documented prompt-text query, so matching is done locally while walking its cursor feed. The selected model, ratings, sort and period still apply. Targeted collection uses a bounded scan of 200–1,000 pages depending on the target count; rare terms can return fewer results. The term is stored in dataset collection metadata, not as an API credential.

### Review image previews

Click View image on a Civitai prompt to resolve its saved image ID through the documented public images endpoint. The server uses the saved Civitai credential (or environment key), if present, and checks that the reference belongs to the selected dataset and that the returned image matches the saved ID and rating scope. The browser loads the returned HTTPS Civitai CDN image on demand. No API credential reaches the browser and image files are not added to the prompt library. The image opens in a fixed-size, viewport-constrained modal above the Review tab. Images fit without cropping, and the saved, selectable prompt scrolls independently below the image. Click the image to open its CDN URL in a new tab, or Open on Civitai to open the original page. Previous and Next at the bottom left and right browse reference-image prompts in the current filtered order, skipping prompts without reference images and crossing page boundaries as needed. Close is centered in the bottom control bar. Clicking the backdrop, pressing Escape, or using Close dismisses the image modal; Review remains on the last visited page with its filters intact. Rewritten and cleaned prompts display the original reference, not a new generation. New collections retain the originating API host in each membership; older collected sets use their saved collection host, and legacy derived sets without host provenance use civitai.com. Missing, removed, restricted or reclassified images may be unavailable. Non-Civitai prompts have no preview button.

### Word tags in Process

Search words in the selected datasets (and any imported text). Autocomplete displays up to 30 matching whole words with counts of prompt memberships containing each word, not total occurrences. Counts reflect metadata filters before word tags or sampling. Click a suggestion or use arrow keys and Enter to add a positive tag. Each chip has a +/− polarity toggle on the left and red × removal on the right. All positive words must occur, and any negative word excludes a prompt. Matching is Unicode case-insensitive whole-word matching, not substring matching. Word tags apply before random/range selection, CPU cleanup, and GPU rewriting. Clear tags restores untagged selection. Up to 50 tags may be selected.

Word tags are also available in Review and Prepare. Each tab has its own tag selection. Review combines whole-word include/exclude rules with literal prompt-text search and metadata filters; suggestions count memberships before word tags are applied, and changing a tag returns to page 1. Review remains read-only. Prepare counts word occurrences per eligible membership after rating and word-length restrictions, before source weighting and sampling. Its live coverage summary and saved preparation report show unique prompts and memberships before/after tags, including the retained percentage. Positive tags can narrow concept coverage; leave tags empty for unrestricted calibration. The same filter is applied to both preparation preview and save, before source quotas, global deduplication and the deterministic train/validation split. Existing source restrictions and validation limits still apply.

### Capacity-aware source sliders

Prepare shows only explicitly added source datasets, each with a contribution slider, utilization indicator and Remove button. Use Add dataset to open a searchable list of available saved sets; click a result to add it and continue searching to add more, then click Done. Already added and incomplete sets are excluded from the picker. Remove only clears the preparation selection, not the saved dataset. Percentages refer to the requested total, while usage compares allocated prompts with each source's eligible unique count. Initial/reset allocation is proportional to eligible source capacity for unlocked sources. Each selected source has a Lock checkbox beside its slider. Lock preserves its exact prompt count (not its percentage) while other sliders, target total, filters or Reset proportional change. Only unlocked sources redistribute. Locks persist during the browser session and are removed when a source is deselected or deleted. If a locked count exceeds eligible capacity or the target, the allocation is blocked until the conflict is resolved; if all available unlocked capacity is insufficient, a shortfall is shown. Selection changes restore proportional allocation for unlocked sources; changing target or filters preserves manual relative preferences where possible. The sum is capped by the global distinct eligible count, so insufficient capacity appears as an explicit shortfall. Counts are estimated until preview: overlapping source sets can have additional quota constraints. The backend uses exact integer allocations and repairs greedy overlap conflicts with a maximum-flow assignment when necessary. It never silently moves an infeasible requested quota into a different source. Preview reports exact achievable counts; saving requires the requested total and validation split. Existing API callers using relative weights remain supported.

The Dataset Manager launcher toggles the dialog open and closed. The dialog uses an independent pointer shield with a cutout for the original sidebar icon, because native showModal makes all outside buttons inert. Keyboard events remain inside the dialog; arrow keys, selection, editing shortcuts, and autocomplete continue to use their normal handlers. Escape closes the dialog (or dismisses active word suggestions first), and Tab stays within the dialog. Closing does not cancel background collection, rewrite, or calibration jobs.

Preparation coverage reports use a read-only selectable text field and a Copy report button, with a native selection fallback on non-secure LAN deployments. The dialog also isolates pointer events without suppressing native selection or editing defaults.

### Extension updates

The header automatically checks for updates to the currently checked-out official branch when opened (network results cached for five minutes), and Check requests a fresh result. Update requires confirmation and installs only a fast-forward change in this extension's independent official Git checkout. Local modifications, untracked files, detached HEAD, unofficial branches, forks, divergence and unfinished Git operations block installation. Active Dataset Manager jobs also block updates. The tool never resets files, installs dependencies, updates other extensions or restarts ComfyUI automatically. After updating, Restart ComfyUI requests a confirmed server restart only when all workflows and Dataset Manager jobs are idle. It preserves the original Python launch arguments, supports the comfy-cli reboot marker, and refreshes the browser after detecting a new server boot. If restart is unsupported or fails, restart manually. After successful installation, the header shows Restart required and new Dataset Manager processing jobs are blocked until the server is restarted. Use Restart ComfyUI after saving workflows, or restart manually and hard-refresh the browser. Non-Git or restricted installations require a manual update. Only expose ComfyUI to trusted users; like other local ComfyUI operations, this endpoint can change the server's files.

### Branch selector
The header branch selector immediately to the right of Check lists official remote branches, with the installed branch selected. Selecting a different branch asks for confirmation and switches only a clean checkout with idle workflows and Dataset Manager jobs. Destination branches with local-only commits or divergence are refused. Updates follow the selected branch, and any successful switch requires a restart. Check refreshes the branch list. No branch is created on GitHub by this UI.

### Experimental Anima semantic pairs (anima branch)
In Process choose GPU — LLM modification, then the Anima — semantic prompt pairs rewrite preset. Preview several results and save a new dataset. Each successful rewrite stores the original student prompt and enhanced teacher prompt with content hashes; unchanged successful results are valid controls. Failed fallback rows are not pairs. In Prepare enable Anima semantic pairs only and add the resulting datasets. Eligibility, source quotas, tags and deduplication use the original prompt, while both texts are exported in the immutable snapshot. Ratings refer to the original input only. Standard prepared calibration refuses semantic snapshots until adapter-aware training is implemented. See docs/anima-semantic.md.
