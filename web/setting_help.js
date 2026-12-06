// Plain-text, native hover help. Shared by all Dataset Manager panels.
export const help = {
    "Collection source": "Choose Civitai for community image-generation prompts or Hugging Face for public text datasets. Both save to the same local prompt library.",
    "Set name": "Unique name for the collected set (1–80 characters). Use a new name for each collection batch; existing sets are not overwritten.",
    "Source": "Civitai API host. Choose the host accessible from your server and account; the selected API key is sent only to this host.",
    "Base model": "Choose from Civitai’s current base-model catalog, or enter an identifier manually. Limits collected prompts to matching model metadata; does not select a local checkpoint.",
    "Search term (optional)": "Keep only prompts containing this literal phrase, ignoring case and repeated whitespace. Leave blank for the normal feed. Civitai does not support server-side prompt search through its public image endpoint, so matches are filtered locally and rare terms may return fewer results. Commas are literal, not OR operators.",
    "Unique prompt target": "Requested number of distinct prompts in this collection. Duplicates are skipped, so the actual count can be lower if the source is exhausted or the scan limit is reached. Text already in the library can be reused across sets.",
    "Sort": "Orders the Civitai feed before sampling. Most Reactions favors popular images; Most Collected favors saved images; Most Comments favors discussion; Newest favors recent images; Random requests random ordering where supported.",
    "Period": "Time window for the Civitai feed. AllTime includes the available history; Year, Month, Week and Day narrow the collection.",
    "Content ratings": "Select any combination of source content ratings. Collection is still subject to the API and account permissions. Unknown or blocked ratings are excluded from Civitai collection.",
    "PG": "Include records classified PG by Civitai.",
    "PG-13": "Include records classified PG-13 by Civitai.",
    "R": "Include records classified R by Civitai.",
    "X": "Include records classified X by Civitai.",
    "XXX": "Include records classified XXX by Civitai.",
    "Civitai API key": "Enter a new key to save or replace the server credential. Leave blank to use the saved key, or CIVITAI_API_KEY if no key is saved. Never saved in workflows or browser storage.",
    "Save API key": "Persist the entered API key on the ComfyUI server. It survives restarts and is stored in an owner-only plaintext file on Linux.",
    "Clear saved API key": "Delete the saved server credential. An environment-provided key remains available if configured.",
    "Hugging Face dataset": "Select a public text dataset used by PlatoKeys. PartiPrompts emphasizes compositional challenges; COCO provides everyday scene captions; the Stable Diffusion sets provide community prompt vocabulary.",
    "Shuffle seed": "Controls the reproducible shuffled stream (default 42). Keep the same dataset and seed when continuing with an offset; upstream dataset changes can alter ordering.",
    "Stream offset": "Number of rows to skip in the shuffled stream before collecting. Zero starts at the beginning. Use the returned next offset for another batch; skipping large offsets takes time.",
    "Minimum characters": "Reject prompts shorter than this many characters after trimming outer whitespace. Default 10. This is not a token count.",
    "Maximum characters": "Reject prompts longer than this many characters after trimming outer whitespace. Default 1200. This is not a token limit.",
    "Use last completed offset": "Fill the offset from the last completed Hugging Face import with matching dataset and seed. Choose a new set name before starting another import.",
    "Collect and save": "Start a collection and save the resulting set to the shared SQLite library. No image files are downloaded. Closing this modal does not stop a collection.",
    "Cancel collection": "Stop the current collection without publishing a partial set. A Hugging Face cancellation may wait for the current network read.",
    "Refresh": "Reload the saved dataset list from the server, including sets created elsewhere.",
    "Optional TXT / JSONL import": "Add a local text file to this processing run. TXT uses one prompt per line; JSONL accepts strings or prompt/text/caption records. Browser imports are limited to 512 KiB.",
    "Clear import": "Remove the pending browser-imported text from this session. Does not delete any saved dataset.",
    "Processing preset": "Clean: whitespace, model tags and exact duplicates. Diverse: also lexical near deduplication and length balancing. Popular + diverse: additionally favors reaction/collection counts. Custom: individual settings.",
    "Normalize whitespace": "Collapse whitespace, including line breaks and tabs, to single spaces. Useful for consistency, but may alter formatting in structured prompts. Original records are retained.",
    "Remove model invocation tags": "Remove explicit LoRA, LyCORIS, embedding and hypernetwork invocation tags. Other prompt content is retained.",
    "Exact deduplication": "Keep one representative for prompts that match after case-folding and whitespace normalization. This is separate from exact-text storage deduplication.",
    "Lexical near deduplication": "Find similar word sequences using approximate SimHash candidates and Jaccard similarity. Can miss paraphrases; this is not semantic deduplication.",
    "Balance word lengths": "When reducing the output count, sample across word-length buckets rather than letting the largest bucket dominate. Has no effect on the count when all surviving prompts are retained.",
    "Prefer popular representatives": "Prefer prompts with higher saved reaction and collection counts during duplicate selection and sampling. Prompts without popularity metadata have no score.",
    "Minimum words": "Reject prompts with fewer word-like units than this threshold. Default 1. Word counts are lexical estimates, not model tokens.",
    "Maximum words (0 = unlimited)": "Reject prompts exceeding this lexical word count. Zero disables the upper limit. Actual model token counts may differ substantially.",
    "Output count (0 = all)": "Maximum number of surviving prompts to save. Zero retains all eligible prompts after cleanup and deduplication. Does not add prompts to fill a shortfall.",
    "Near-duplicate similarity": "Minimum Jaccard similarity for lexical duplicate removal (0.5–1.0; default 0.85). Lower values remove more loosely related wording; higher values are more conservative.",
    "Seed": "Controls deterministic sampling and ordering. Use the same seed, source sets and settings to reproduce a selection.",
    "New set name": "Unique name for the processed output. Originals remain unchanged; the new set and its processing report are stored in SQLite.",
    "Analyze / preview": "Run the selected processing operations and show before/after statistics without saving an output set.",
    "Process and save": "Run the selected processing operations and save a new dataset and report. The original sets are not modified.",
    "Prepared dataset name": "Unique name for a calibration-ready snapshot. The selected prompts and split are immutable; use a new name for revisions.",
    "Preparation preset": "Balanced lengths: sample across word-length buckets. Random sample: seeded sampling without length balancing. Popular + balanced: favors popularity within length buckets. Custom: individual settings.",
    "Total prompts": "Exact requested dataset size, including validation prompts (20–50,000). Saving requires all requested source quotas to be met. A prepared set overrides the calibrator's quality-preset prompt count.",
    "Validation prompts (up to 10%)": "Number of selected prompts held out from fitting. Included in the total, not additional. Upstream calibration limits this to 10% of total prompts; the prepared split is preserved.",
    "Balance word-length buckets": "Interleave short and long prompt buckets within each selected source. Balances lexical length, not semantic categories or model token counts.",
    "Prefer popular prompts": "Favor prompts with higher saved popularity scores within each source or length bucket. Unscored prompts receive no popularity preference.",
    "Include unrated prompts": "Allow prompts without a recognized content rating, including most Hugging Face imports. Unrated does not mean PG.",
    "Preview coverage": "Compute the requested sample and show source quotas, vocabulary retention, length distribution and train/validation counts without saving.",
    "Prepare dataset": "Save the selected prompts and fixed split as a calibration-ready SQLite snapshot. Does not pre-encode activations. Adjust source allocations, filters or total if the requested quotas cannot be met.",
    "Close": "Close this modal. Session settings are retained; active collection work continues on the server.",
};
export function tip(element, description) {
    if (!element || !description) return element;
    element.title = description;
    // Accessible description for focusable controls without adding visible clutter.
    if (element.matches("input,select,button,a")) element.setAttribute("aria-description", description);
    return element;
}
export function fieldTip(input, description) {
    tip(input, description);
    if (input?.parentElement?.tagName === "LABEL") tip(input.parentElement, description);
    return input;
}
