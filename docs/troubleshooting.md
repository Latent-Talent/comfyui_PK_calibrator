# Troubleshooting

[Back to README](../README.md) · [Dataset Manager](dataset-manager.md) · [Calibration](calibration.md)

| Symptom | What to check |
| --- | --- |
| Node or modal missing | Restart ComfyUI, refresh browser, check server import errors, ensure recent V3-compatible ComfyUI and upstream PlatoKeys are installed. Remove obsolete standalone calibrator directories from custom_nodes. |
| Sidebar opens a panel | Current frontend supports onToggle. Older versions use a compatibility fallback; use the node link or application menu if needed. |
| Civitai API key appears blank | Saved keys are intentionally not returned to the browser. Check credential status and leave the field blank to reuse. |
| Civitai HTTP error | Check API access/key, host, base model, supported sort/period and content permissions. No images are downloaded. |
| Civitai collected fewer than requested | Feed exhausted, metadata missing, rating/model mismatch, duplicates or page limit. Check scanned and saved counts. |
| Set already exists | Use the saved set in Process, choose a unique output name, or explicitly delete it before recollecting. |
| Hugging Face import fails | Check datasets installation, connectivity, upstream source availability and local storage. |
| HF cancellation is slow | Streaming cancellation waits for the current network read to return. |
| Filter shows no matches | Check field availability, exact rating or text values, missing-field behavior and AND logic. |
| Count is lower after processing | Length bounds, invalid text, duplicates and optional CPU output count can reduce it. |
| Metadata fields missing | Discovery only exposes supported fields found in selected input sets; unknown fields are not inferred. |
| JSONL import fails | Verify one valid JSON record per line, UTF-8 encoding and supported prompt text field. Error reports the line number. |
| Processing exceeds limit | Select fewer source sets or smaller collected batches. The 50,000-record / 64 MiB cap applies before filtering. |
| LLM model is not listed | Check ComfyUI's registered text_encoders directory, then Refresh models. |
| LLM generation fails | Confirm model supports native TextGenerateV2 and chosen CLIP type; check ComfyUI console, memory and queue. Test a short preview first. |
| LLM invalid JSON | Increase Max output tokens or use a more instruction-following model; use keep only if retaining originals on invalid output is acceptable. |
| Rewrites repeat additions | Try a nonzero Previous processed prompts count and an explicit diversity instruction. This is local context, not global duplicate control. |
| Rewritten prompts lose content ratings | Changed text is not assumed to have the original rating; use Original content rating for provenance or include unrated in Prepare if appropriate. |
| Rewrite waits in queue | The Dataset Manager waits for the currently executing workflow to finish, then reserves the native worker before pending workflows. Check the modal status. |
| Prepare cannot save | Inspect requested vs actual quotas. Reduce total or adjust weights/filters for overlapping or insufficient source sets. |
| Validation count rejected | Set it to at most 10% of total, including validation in total. |
| Prepared set not listed on node | Refresh prompt_set. Ensure the selected set was saved, not only previewed. |
| Prepared counts differ from quality | Prepared datasets deliberately override quality/num_prompts/val_prompts. |
| Calibration model fails to load | Verify checkpoint format, loader type and architecture. Not all quantized checkpoints are supported. |
| Layer tap mismatch | Restore automatic source/target layers; default Krea 2 uses 12 source taps and does not allow concatenation. |
| Calibration out of memory or disk | Lower batch_size or max_length, use smaller test corpus or compatible checkpoint, choose a larger scratch drive. |
| Calibration fails | Review ComfyUI console and output/plato_calibration_logs/ for the failing step. |
| Deleted set reappears in a workflow | Refresh the node dropdown and select another saved set. Existing workflow references are not automatically rewritten. |

## Update procedure

```bash
cd ~/ComfyUI/custom_nodes/comfyui_PK_calibrator
git pull
```

Restart ComfyUI and refresh the browser. Check server logs if the extension does not import. The upstream repository has its own update process; update deliberately and verify compatibility with the calibrator.

## Data recovery

Do not delete the SQLite library to resolve a processing error. Back it up first. Legacy JSONL files remain separate; the database automatically imports eligible root JSONL files by name. A legacy file whose set was explicitly deleted must be renamed to a new name before reimport. Generated snapshots in .exports/ are calibration inputs, not the authoritative live database.

Deleting a set does not remove other datasets or existing calibrated keys. A consistent database backup is the preferred way to recover accidentally deleted records.

## Reporting an issue

Provide the extension commit, ComfyUI and frontend versions, upstream PlatoKeys version, the failing operation and settings, the relevant console/log excerpt, and expected vs actual behavior. For model errors include the checkpoint type, CLIP type, device and available memory. For dataset errors include the source/provider, set counts, filters and selection mode. Remove API keys and private prompt content from shared reports. Use the repository's issue tracker if enabled.

If a rewrite stops after an invalid response or interruption, open Process → Saved rewrite jobs and select Resume / retry failed. The named output contains committed results. Missing and fallback rows can be retried; successful rows are not regenerated. Use Finalize saved prompts only when intentionally accepting a partial dataset. Jobs from before durable checkpoint support cannot be recovered.
