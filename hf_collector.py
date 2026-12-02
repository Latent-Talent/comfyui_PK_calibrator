"""Stream the same public text datasets as upstream PlatoKeys, retaining provenance."""
from __future__ import annotations

SOURCES = {
    "parti": {"label": "PartiPrompts", "repo": "nateraw/parti-prompts", "column": "Prompt", "split": "train"},
    "coco": {"label": "MS COCO captions", "repo": "ChristophSchuhmann/MS_COCO_2017_URL_TEXT", "column": "TEXT", "split": "train"},
    "sd": {"label": "Stable Diffusion Prompts", "repo": "Gustavosta/Stable-Diffusion-Prompts", "column": "Prompt", "split": "train"},
    "sd2m": {"label": "Stable Diffusion Prompts 2.47M", "repo": "FredZhang7/stable-diffusion-prompts-2.47M", "column": "text", "split": "train"},
}
# Preserve useful categorical fields without retaining image URLs or binary columns.
META_FIELDS = {"category", "challenge", "style", "language", "lang", "source", "id", "image_id", "caption_id"}


def validate(data, library):
    if not isinstance(data, dict):
        raise ValueError("Invalid import settings.")
    name = data.get("name")
    if not isinstance(name, str):
        raise ValueError("Enter a dataset name.")
    name = name.strip()
    if library.exists(name):
        raise ValueError("A set with this name already exists.")
    source = data.get("dataset", "parti")
    if not isinstance(source, str) or source not in SOURCES:
        raise ValueError("Select a supported Hugging Face dataset.")
    config = {"name": name, "dataset": source, "provider": "huggingface"}
    for key, default, low, high in (
        ("count", 2000, 1, 50000), ("seed", 42, 0, 2147483647),
        ("offset", 0, 0, 5000000), ("min_chars", 10, 1, 32000),
        ("max_chars", 1200, 1, 32000),
    ):
        value = data.get(key, default)
        if type(value) is not int or not low <= value <= high:
            raise ValueError("Invalid " + key + " (allowed " + str(low) + "–" + str(high) + ").")
        config[key] = value
    if config["min_chars"] > config["max_chars"]:
        raise ValueError("Minimum characters must not exceed maximum.")
    config.update(SOURCES[source])
    return config


def collect(config, cancelled, update, loader=None):
    """Only the caller may publish. Cooperative cancellation never publishes partial results."""
    if loader is None:
        try:
            from datasets import load_dataset
        except ImportError:
            raise RuntimeError("Install the Hugging Face datasets package in ComfyUI's Python environment.") from None
        loader = load_dataset
    if cancelled.is_set():
        return [], config["offset"]
    ds = loader(config["repo"], split=config["split"], streaming=True, token=False)
    # The same seed and offset identify a position in this shuffled stream,
    # assuming the upstream dataset revision has not changed.
    ds = ds.shuffle(seed=config["seed"], buffer_size=512)
    rows, seen = [], set()
    scanned = 0
    next_offset = 0
    scan_limit = max(10000, config["count"] * 20)
    for index, item in enumerate(ds):
        if cancelled.is_set():
            return [], next_offset
        next_offset = index + 1
        if index < config["offset"]:
            if next_offset % 1000 == 0:
                update(collected=0, scanned=0, next_offset=next_offset,
                       message="Skipping to requested offset.")
            continue
        scanned += 1
        if isinstance(item, dict):
            text = item.get(config["column"])
            if isinstance(text, str) and config["min_chars"] <= len(text.strip()) <= config["max_chars"]:
                key = " ".join(text.casefold().split())
                if key and key not in seen:
                    seen.add(key)
                    metadata = {}
                    for k, v in item.items():
                        if k.casefold() in META_FIELDS and isinstance(v, (str, int, bool)):
                            metadata[k] = v[:4000] if isinstance(v, str) else v
                    rows.append({"prompt": text, "source": "huggingface",
                                 "hf_repo": config["repo"], "hf_split": config["split"],
                                 "hf_stream_position": index, "hf_seed": config["seed"],
                                 "hf_metadata": metadata})
        if scanned % 100 == 0 or len(rows) >= config["count"]:
            update(collected=len(rows), scanned=scanned, next_offset=next_offset,
                   message="Streaming prompts.")
        if len(rows) >= config["count"] or scanned >= scan_limit:
            break
    update(collected=len(rows), scanned=scanned, next_offset=next_offset)
    return rows, max(config["offset"], next_offset)
