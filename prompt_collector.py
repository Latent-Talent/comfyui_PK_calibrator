"""Local prompt-set storage and Civitai metadata collection."""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import aiohttp
import folder_paths
if __package__:
    from .prompt_library import PromptLibrary
    from .civitai_credentials import resolve_key
else:
    from prompt_library import PromptLibrary
    from civitai_credentials import resolve_key

NONE = "(none)"
HOSTS = {"civitai.red", "civitai.com"}
SORTS = {"Most Reactions", "Most Collected", "Most Comments", "Newest", "Random"}
PERIODS = {"AllTime", "Year", "Month", "Week", "Day"}
RATING_MASK = 31  # Public Civitai rating bits; excludes Blocked and unknown bits.
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}\Z")


def set_dir():
    root = Path(folder_paths.models_dir) / "plato_prompt_sets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def set_path(name):
    if not isinstance(name, str) or not NAME.fullmatch(name) or name.endswith((".", " ")):
        raise ValueError("Use a set name of 1–80 letters, numbers, spaces, underscores, dots or hyphens.")
    return set_dir() / (name + ".jsonl")


def library():
    return PromptLibrary(set_dir())


def resolve_set(name):
    return library().export(name)


def set_names():
    return [NONE] + [item["name"] for item in library().info() if not item.get("incomplete")]


def set_info():
    return library().info()


def validate_config(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid request.")
    name = data.get("name", "").strip()
    set_path(name)  # Validate the name, but SQLite owns name availability.
    if library().exists(name):
        raise ValueError("A set with this name already exists. Use Process to reuse the existing prompts, or choose a new set name.")
    host = data.get("host", "civitai.red")
    model = data.get("base_model", "Krea 2").strip()
    sort = data.get("sort", "Most Reactions")
    period = data.get("period", "AllTime")
    count = data.get("count", 2000)
    ratings = data.get("ratings", 1)
    search = data.get("search_term", "")
    if not isinstance(search, str) or len(search) > 200:
        raise ValueError("Search term must be text of at most 200 characters.")
    search = search.strip()
    if type(ratings) is not int or not 1 <= ratings <= RATING_MASK:
        raise ValueError("Select at least one valid content rating.")
    if host not in HOSTS or sort not in SORTS or period not in PERIODS:
        raise ValueError("Unsupported source, sort or period.")
    if not model or len(model) > 100 or "," in model:
        raise ValueError("Specify one valid Civitai base model.")
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("Prompt target must be between 1 and 10,000.")
    key = resolve_key(data.get("api_key", ""))
    return {"name": name, "host": host, "model": model,
            "sort": sort, "period": period, "count": count, "ratings": ratings,
            "search_term": search}, key


def rating_bits(item):
    """Prefer precise numeric metadata; reject unknown or blocked levels."""
    if item.get("browsingLevel") is not None:
        value = item["browsingLevel"]
        return value if type(value) is int and 1 <= value <= RATING_MASK else 0
    legacy = item.get("nsfwLevel")
    # Legacy X does not distinguish X from XXX; require both selected.
    if isinstance(legacy, str):
        return {"None": 1, "PG": 1, "Soft": 2, "PG-13": 2,
                "Mature": 4, "R": 4, "X": 24, "XXX": 16}.get(legacy, 0)
    if item.get("nsfw") is False:
        return 1
    return 0


def extract(item, model, ratings=1):
    if not isinstance(item, dict) or item.get("baseModel") != model:
        return None
    level = rating_bits(item)
    if not level or level & ratings != level:
        return None
    meta = item.get("meta")
    if not isinstance(meta, dict):
        return None
    prompt = meta.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None
    prompt = prompt.strip()
    if len(prompt) > 32000:
        return None
    stats = item.get("stats") or {}
    if not isinstance(stats, dict):
        stats = {}
    return {"prompt": prompt, "source": "civitai", "image_id": item.get("id"),
            "base_model": model, "rating_bits": level, "stats": {k: v for k, v in stats.items()
                                          if isinstance(k, str) and type(v) is int}}


def dedupe_key(prompt):
    return " ".join(prompt.casefold().split())


def publish(name, rows, kind="collected", metadata=None):
    return library().publish(name, rows, kind, metadata)


def parse_base_models(data):
    """Read the complete public enum, not just on-site generation models."""
    values = data.get("BaseModel") if isinstance(data, dict) else None
    if not isinstance(values, list):
        raise ValueError("Invalid Civitai base-model list.")
    models = sorted({v for v in values if isinstance(v, str) and v.strip() == v
                     and 0 < len(v) <= 100 and "," not in v}, key=lambda v: (v.casefold(), v))
    if not models:
        raise ValueError("Civitai returned no base models.")
    return models


async def fetch_base_models(host):
    if host not in HOSTS:
        raise ValueError("Unsupported Civitai source.")
    endpoint = "https://" + host + "/api/v1/enums"
    # Public endpoint: never send a saved API key for model discovery.
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12),
                                     headers={"Accept": "application/json"}) as session:
        async with session.get(endpoint, allow_redirects=False) as response:
            if response.status != 200:
                raise RuntimeError("Civitai base-model list unavailable.")
            return parse_base_models(await response.json())


async def get_page(session, endpoint, params):
    for attempt in range(5):
        async with session.get(endpoint, params=params, allow_redirects=False) as response:
            if response.status == 200:
                data = await response.json()
                if not isinstance(data, dict) or not isinstance(data.get("items"), list):
                    raise RuntimeError("Unexpected Civitai response.")
                return data
            if response.status in (429, 500, 502, 503, 504) and attempt < 4:
                try:
                    delay = float(response.headers.get("Retry-After", 2 ** attempt))
                except ValueError:
                    delay = 2 ** attempt
                await asyncio.sleep(max(1, min(delay, 120)))
                continue
            raise RuntimeError(f"Civitai returned HTTP {response.status}. Check the key, model and source.")
    raise RuntimeError("Civitai retry limit reached.")


async def collect(config, key, update):
    rows, seen, cursors = [], set(), set()
    params = {"baseModels": config["model"], "sort": config["sort"],
              "period": config["period"], "withMeta": "true", "type": "image",
              "limit": "100", "browsingLevel": str(config.get("ratings", 1))}
    endpoint = "https://" + config["host"] + "/api/v1/images"
    target = config["count"]
    scanned = 0
    search = dedupe_key(config.get("search_term", ""))
    # The public images API ignores query/tagName; match actual prompt text locally.
    # A targeted collection may need more pages, but retain a strict request cap.
    page_limit = min(1000, max(200 if search else 50, target // 5))
    async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=60),
            headers={"Authorization": "Bearer " + key, "Accept": "application/json"}) as session:
        # Bound requests even when a feed contains very little public metadata.
        for page in range(1, page_limit + 1):
            data = await get_page(session, endpoint, params)
            for item in data["items"]:
                scanned += 1
                row = extract(item, config["model"], config.get("ratings", 1))
                if row is None:
                    continue
                normalized = dedupe_key(row["prompt"])
                if search and search not in normalized:
                    continue
                if normalized in seen:
                    continue
                seen.add(normalized)
                row["civitai_host"] = config["host"]
                rows.append(row)
                if len(rows) >= target:
                    break
            update(collected=len(rows), scanned=scanned, pages=page)
            cursor = (data.get("metadata") or {}).get("nextCursor")
            if len(rows) >= target or not cursor or cursor in cursors:
                break
            cursors.add(cursor)
            params["cursor"] = cursor
            await asyncio.sleep(0.3)
    if not rows:
        if search:
            raise RuntimeError(f"No public prompts containing the search term were found in {scanned:,} scanned images. Try a broader term, a different sort or time period, or another base model.")
        raise RuntimeError("No matching public prompts found. Check the base model and API access.")
    return rows
