"""Video-only H3 calibration prompts; independent of teacher activation caches."""
from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path
from .prompt_corpus import load_prompts_from_file

DATASET = "Alissonerdx/PlatosKey-H3-Calibration-Dataset"
SUBSET = "text_multilingual_50k"
REF = re.compile(r"<\s*(?:picture|video|audio)\s*\d+\s*>|<\|(?:vision_start|vision_end|image_pad|video_pad)\|>", re.I)


def eligible(row):
    text = row.get("prompt")
    return (isinstance(text,str) and bool(text.strip()) and not REF.search(text)
            and str(row.get("style","")).lower() != "edit_ref")


def sample_rows(rows, count, seed, seen=()):
    """Reservoir sample each language, then round-robin to limit language imbalance."""
    if count <= 0:
        return []
    rng = random.Random(seed)
    keys = set(seen)
    pools = defaultdict(list)
    totals = defaultdict(int)
    for row in rows:
        if not eligible(row):
            continue
        text = row["prompt"].strip()
        key = " ".join(text.casefold().split())
        if key in keys:
            continue
        keys.add(key)
        lang = str(row.get("language") or "unknown")
        pool = pools[lang]
        totals[lang] += 1
        if len(pool) < count:
            pool.append(text)
        else:
            j = rng.randrange(totals[lang])
            if j < count:
                pool[j] = text
    languages = sorted(pools)
    rng.shuffle(languages)
    for pool in pools.values():
        rng.shuffle(pool)
    result = []
    while len(result) < count and languages:
        next_languages = []
        for lang in languages:
            if len(result) >= count:
                break
            pool = pools[lang]
            if pool:
                result.append(pool.pop())
            if pool:
                next_languages.append(lang)
        languages = next_languages
    return result


def gather_h3_prompts(num_prompts=3000, *, prompts_file=None,
                      include_domain_mix=False, seed=42, mix=False):
    rng = random.Random(seed)
    prompts = []
    seen = set()
    labels = []
    if prompts_file is not None:
        local = load_prompts_from_file(prompts_file)
        rng.shuffle(local)
        for text in local:
            if not text.strip():
                continue
            if REF.search(text):
                raise ValueError("H3 text-only corpus contains a reference placeholder. Remove reference prompts or choose another set.")
            key = " ".join(text.casefold().split())
            if key not in seen:
                seen.add(key)
                prompts.append(text)
            if len(prompts) == num_prompts:
                break
        labels.append(f"file:{Path(prompts_file).name}({len(prompts)})")
    if len(prompts) < num_prompts and (prompts_file is None or mix):
        from datasets import load_dataset
        rows = load_dataset(DATASET, SUBSET, split="train", streaming=True)
        additional = sample_rows(rows, num_prompts-len(prompts), seed, seen)
        prompts.extend(additional)
        labels.append(f"H3-multilingual-text({len(additional)})")
    if len(prompts) != num_prompts:
        raise ValueError(f"H3 requested {num_prompts} unique text prompts, found {len(prompts)}. Lower the count or add a larger set.")
    rng.shuffle(prompts)
    return prompts, "+".join(labels)
