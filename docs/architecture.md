# Architecture and data storage

[Back to README](../README.md)

## Components

| Component | Files | Responsibility |
| --- | --- | --- |
| Extension | __init__.py | V3 Calibrate tab registration and reservation setup |
| App modal | web/prompt_collector.js | Shared tabs, collection status, saved sets, sidebar/menu entry points |
| Process UI | web/prompt_processor.js, prompt_scope.js, prompt_rewrite.js | Filtering, subset selection, CPU and LLM processing controls |
| Prepare UI | web/prompt_prepare.js | Source weights, coverage and snapshot building |
| Help/presets | web/setting_help.js, calibration_presets.js | Tooltips and browser-local calibration profiles |
| Collection | collector_routes.py, prompt_collector.py, hf_collector.py | Civitai requests, streaming HF imports, job status/cancel |
| Storage | prompt_library.py, civitai_credentials.py | SQLite library, legacy migration, credential persistence |
| Processing | processing/datasets.py, scope.py, pipeline.py, processing_routes.py | Input loading, metadata discovery, rule matching, seeded subset and CPU operations |
| LLM rewrite | processing/rewrite.py, rewrite_jobs.py, worker_reservation.py | Structured editing protocol, exclusive native-worker reservation, progress and save |
| Prepare | processing/prepare.py, prepare_routes.py | Quotas, normalized deduplication, validation allocation |
| Calibration | calibration_routes.py, web/prompt_calibrate.js, runner.py, prompt_mix.py, prepared_calibrate.py, lora_calibrate.py | Subprocess launch, upstream corpus adapters and low-rank refinement |

## SQLite library

Location relative to ComfyUI models directory: plato_prompt_sets/library.sqlite3.

| Table | Purpose |
| --- | --- |
| prompts | Unique exact text and normalized text |
| datasets | Unique name, kind, creation timestamp, JSON report/configuration |
| memberships | Dataset ID and ordinal, referenced prompt ID, source, base model, rating, per-record metadata |
| legacy_errors | Failed legacy imports tracked by filename, size and modification time |
| deleted_legacy | Tombstones suppressing automatic reimport of deleted names |

The library uses foreign keys, WAL mode and transactions. Exact prompt text can be shared by multiple datasets; provenance remains per membership. Normalized duplicate removal is an operation-level policy, not a global database uniqueness constraint.

Dataset kinds include collected, processed, prepared and legacy. Browser imports are used as processing input rather than automatically published as their own set. Process and Prepare create new sets instead of updating existing rows. The stored processing report includes scope, filters, settings and counts. LLM reports additionally include the generation settings and changed/failed counts.

Legacy JSONL files in the root directory are imported by name without modifying originals. A generated JSONL snapshot under .exports/ is materialized for calibration, with ASCII-safe JSON escaping to protect record boundaries. Processing reads SQLite directly. The database is authoritative for set existence.

Deletion removes memberships and only those texts that no other membership references, in one database transaction. Legacy source files, old report sidecars and generated exports are intentionally retained. Deletion does not guarantee SQLite file shrinkage or secure erasure.

### Backup

Use a SQLite-consistent backup of library.sqlite3. When copying files manually, shut down ComfyUI and ensure SQLite is closed; do not assume copying a live WAL database file alone is a complete backup. Preserve legacy files and the models/plato_keys outputs separately if needed. Credentials are stored outside the model directory; manage them separately rather than sharing them with datasets.

## Execution model

- Collection runs outside the ComfyUI generation queue. Civitai uses asynchronous HTTP, HF streams in a worker thread. One active collection per server; completed jobs publish transactionally.
- CPU processing and preparation use worker threads. Scope preview has a separate lock and performs lightweight counts unless exact CPU counts are requested. Both CPU and LLM modes use the same filtering/sampling pipeline.
- LLM rewriting reserves the native prompt worker at its get() boundary, before the next queued workflow. The reservation adapter is installed at custom-node initialization. It invokes the native CLIPLoader and TextGenerateV2 directly on the worker under inference mode; no synthetic workflow, node IDs, or workflow-history entry are created. The queue mutex is released during GPU work so normal workflow submission and inspection remain available. Job state exposes progress and bounded examples through the status route; a thread-scoped progress hook prevents stale workflow-node attribution. Native model management controls device placement.
- LLM cancellation withdraws the pending reservation or signals interruption only for the matching active reservation, with cooperative checks between prompts. The interrupt flag is cleared before the worker resumes normal jobs. Every completed prompt is committed together with its durable status; incomplete datasets can be resumed or explicitly finalized.
- Calibration uses a subprocess to isolate upstream scripts and encodes both source and target there. Prompt-mixing/prepared wrappers patch only the child process's corpus function; upstream source files are not modified. This path is not a shared in-process activation cache.

## Internal HTTP routes

All paths below have the prefix /pk_calibrator. These are the Dataset Manager's internal routes, not an authenticated public API or a versioned stability guarantee.

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /sets | List sets and library counts |
| GET | /set_names | Calibrator dropdown values |
| POST | /sets/delete | Delete by name with confirm: true |
| GET | /collector/status | Collection job state |
| POST | /collector/start | Start Civitai collection |
| GET | /collector/hf_sources | Supported HF sources |
| POST | /collector/hf_start | Start HF import |
| POST | /collector/cancel | Cancel collection |
| GET | /collector/credential | Saved/environment credential presence |
| POST | /collector/credential | Save/clear server credential |
| GET | /process/presets | CPU presets |
| POST | /process/scope | Metadata discovery and selection counts |
| POST | /process/analyze | CPU preview |
| POST | /process/save | CPU processing and publish |
| GET | /rewrite/models | Native loader model/type/device choices |
| GET | /rewrite/status | Rewrite job state and examples |
| POST | /rewrite/start | Reserve worker for preview or full rewrite |
| POST | /rewrite/cancel | Cancel rewrite |
| GET | /prepare/presets | Preparation presets |
| POST | /prepare/preview | Coverage and quota preview |
| POST | /prepare/save | Publish prepared snapshot |

A shared processing request carries sets, optional import_text/import_format, scope, filters, options and output_name. Scope modes are all, random and range; range starts at 1. Filters use field/operator/value records. Rating filter display labels map to the existing internal integer mask. The rewrite route adds mode (preview or save) and llm settings. Prepare uses sources (name/weight records), total, validation, seed, filters and sampling toggles.

Do not expose these routes to untrusted clients. The extension assumes the ComfyUI server access boundary. The stored Civitai credential is never returned, but authorized access to the collector permits use/replacement of it. Rewrite examples and saved instructions can contain private prompt content. Review access to the server and its files accordingly.

## Tests and maintenance

The tests directory includes tests for library operations, collection, prompt mixing, Unicode processing, preparation, rewrite protocol and scope/filter behavior. Run with the ComfyUI Python environment from the repository directory:

```bash
~/ComfyUI/.venv/bin/python -m unittest discover -s tests -v
```

Some tests use mocked dependencies; native GPU/queue, frontend and external-provider integration require separate validation. No test run is represented by this documentation update.

Current planned but unimplemented capabilities include persistent semantic embeddings, semantic diversity/category optimization, incremental activation caches, persistent fitting statistics. Do not rely on these as existing features.

The rewrite_jobs and rewrite_items tables store a durable fixed input plan, configuration, per-ordinal outcomes, attempt counts and completion sequence. Each SQLite transaction commits both the output membership and completion marker. Restart recovery marks previously active jobs paused. GET /rewrite/jobs lists persisted jobs; POST /rewrite/resume claims a paused/partial/error job; POST /rewrite/finalize explicitly accepts a partial output. Incomplete sets are visible in Collect but blocked as inputs until complete/finalized. The same native worker reservation is used for continuation.

Calibration routes: GET /calibrate/options, GET /calibrate/status, POST /calibrate/start, POST /calibrate/cancel. Calibration shares the native-worker reservation with rewrite. Its subprocess logs are streamed to a bounded modal log buffer and retained on disk. Prepared inputs are snapshotted before execution. The modal uses the conditional Pico CSS distribution in a shadow root, with small layout overrides for dense responsive forms. It does not load third-party resources at runtime.

Native calibration (default) runs a private module instance on the reserved ComfyUI worker, preserving the real model manager/aimdo registry. Local print, tempfile, batch-forward and stats hooks capture progress and cooperative interruption without replacing shared upstream bindings. Ridge LoRA accepts explicit arguments rather than changing process-wide sys.argv in native mode. Isolated subprocess remains selectable. Memory monitor entries are real, not simulated; external direct unload operations should not be invoked during reserved work.
