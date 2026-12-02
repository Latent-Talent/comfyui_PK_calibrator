"""Deterministic, non-destructive lexical processing; no model dependencies."""
from collections import Counter, defaultdict
import hashlib
import json
import random
import re

PRESETS = {
    "Clean": dict(normalize=True, cleanup=True, exact=True, near=False, balance=False, popularity=False),
    "Diverse": dict(normalize=True, cleanup=True, exact=True, near=True, balance=True, popularity=False),
    "Popular + diverse": dict(normalize=True, cleanup=True, exact=True, near=True, balance=True, popularity=True),
    "Custom": {},
}
DEFAULTS = dict(PRESETS["Diverse"], min_words=1, max_words=0, target=0, threshold=0.85, seed=42)
WORD = re.compile(r"[^\W_]+", re.UNICODE)
SYNTAX = re.compile(r"<(?:lora|lyco|embedding|hypernet):[^>\r\n]+>", re.I)
BINS = (10, 25, 50, 100, 200)
LIMIT = 50000


def options(raw):
    if not isinstance(raw, dict):
        raise ValueError("Invalid processing options.")
    out = dict(DEFAULTS)
    for k in out:
        if k in raw:
            out[k] = raw[k]
    for k in ("normalize", "cleanup", "exact", "near", "balance", "popularity"):
        if type(out[k]) is not bool:
            raise ValueError("Invalid processing toggle: " + k)
    for k in ("min_words", "max_words", "target", "seed"):
        if type(out[k]) is not int or not 0 <= out[k] <= (2147483647 if k == "seed" else LIMIT):
            raise ValueError("Invalid numeric setting: " + k)
    if out["max_words"] and out["max_words"] < out["min_words"]:
        raise ValueError("Maximum length must not be less than minimum.")
    if type(out["threshold"]) not in (int, float) or not 0.5 <= out["threshold"] <= 1:
        raise ValueError("Near duplicate threshold must be 0.5–1.")
    return out


def words(text):
    return WORD.findall(text.casefold())


def normalized(text):
    return " ".join(text.casefold().split())


def length_bin(n):
    return next((i for i, bound in enumerate(BINS) if n <= bound), len(BINS))


def summary(rows):
    lengths, vocab, ratings, sources = [], Counter(), Counter(), Counter()
    for row in rows:
        tokens = words(row["prompt"])
        lengths.append(len(tokens))
        vocab.update(tokens)
        ratings[str(row.get("rating_bits", "unknown"))] += 1
        sources[str(row.get("source", "unknown"))] += 1
    lengths.sort()
    n = len(lengths)
    bins = Counter(length_bin(x) for x in lengths)
    return dict(count=n, unique_exact=len({normalized(r["prompt"]) for r in rows}),
                vocabulary=len(vocab), words_total=sum(lengths),
                mean_words=round(sum(lengths)/n, 2) if n else 0,
                median_words=lengths[n//2] if n else 0,
                length_bins={label: bins[i] for i, label in enumerate(
                    ["1–10", "11–25", "26–50", "51–100", "101–200", "201+"])},
                frequent_words=vocab.most_common(20), ratings=dict(ratings), sources=dict(sources))


def popularity(row):
    stats = row.get("stats") or {}
    if not isinstance(stats, dict):
        return 0
    return sum(max(0, stats.get(k, 0)) for k in
               ("likeCount", "heartCount", "laughCount", "cryCount", "collectCount")
               if type(stats.get(k)) is int)


def shingles(text):
    tokens = words(text)
    if len(tokens) < 3:
        return set(tokens)
    return {" ".join(tokens[i:i+3]) for i in range(len(tokens)-2)}


def signature(items):
    # Stable 64-bit SimHash, with band lookup followed by exact Jaccard verification.
    counts = [0] * 64
    for item in items:
        value = int.from_bytes(hashlib.blake2b(item.encode(), digest_size=8).digest(), "little")
        for i in range(64):
            counts[i] += 1 if value & (1 << i) else -1
    return sum(1 << i for i, count in enumerate(counts) if count > 0)


def remove_near(rows, threshold):
    bands, accepted, features = defaultdict(list), [], []
    for row in rows:
        grams = shingles(row["prompt"])
        if not grams:
            accepted.append(row)
            features.append(grams)
            continue
        sig = signature(grams)
        keys = [(i, (sig >> (i*16)) & 65535) for i in range(4)]
        candidates = set()
        for k in keys:
            candidates.update(bands[k][-128:])
        duplicate = any(len(grams & features[i]) / max(1, len(grams | features[i])) >= threshold
                        for i in candidates)
        if duplicate:
            continue
        idx = len(accepted)
        accepted.append(row)
        features.append(grams)
        for k in keys:
            bands[k].append(idx)
    return accepted


def select(rows, config, preserve_order=False):
    rng = random.Random(config["seed"])
    rows = list(rows)
    if not preserve_order:
        rng.shuffle(rows)
    if config["popularity"]:
        rows.sort(key=popularity, reverse=True)
    target = config["target"] or len(rows)
    if not config["balance"] or target >= len(rows):
        return rows[:target]
    # Round-robin across word-length buckets, retaining popularity within each bucket.
    buckets = defaultdict(list)
    for row in rows:
        buckets[length_bin(len(words(row["prompt"])))].append(row)
    from collections import deque
    queues = [deque(buckets[k]) for k in sorted(buckets)]
    result = []
    while len(result) < target and queues:
        next_queues = []
        for q in queues:
            if len(result) >= target:
                break
            result.append(q.popleft())
            if q:
                next_queues.append(q)
        queues = next_queues
    return result


def process(rows, raw_options, preserve_order=False):
    config = options(raw_options)
    if len(rows) > LIMIT:
        raise ValueError("Maximum input is 50,000 prompts.")
    before = summary(rows)
    cleaned, seen = [], set()
    removed = Counter(invalid=0, length=0, exact=0, near=0, sampled=0)
    # Popularity can select the better representative during deduplication.
    if config["popularity"]:
        rows = sorted(rows, key=popularity, reverse=True)
    for row in rows:
        text = row["prompt"]
        if config["cleanup"]:
            text = SYNTAX.sub("", text)
        if config["normalize"]:
            text = " ".join(text.split())
        text = text.strip()
        n = len(words(text))
        if not n:
            removed["invalid"] += 1
            continue
        if n < config["min_words"] or (config["max_words"] and n > config["max_words"]):
            removed["length"] += 1
            continue
        key = normalized(text)
        if config["exact"] and key in seen:
            removed["exact"] += 1
            continue
        seen.add(key)
        cleaned.append(dict(row, prompt=text))
    if config["near"]:
        previous = len(cleaned)
        cleaned = remove_near(cleaned, config["threshold"])
        removed["near"] = previous - len(cleaned)
    result = select(cleaned, config, preserve_order)
    removed["sampled"] = len(cleaned)-len(result)
    return result, dict(before=before, after=summary(result), removed=dict(removed),
                        options=config, engine="lexical-v1")
