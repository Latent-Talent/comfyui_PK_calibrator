"""Versioned Anima student/teacher prompt pairs; no model dependencies."""
import hashlib

FORMAT = "anima-semantic-v1"
INSTRUCTION = """Rewrite the prompt for Anima image generation to improve literal visual adherence. Preserve all specified subjects, identities, counts, clothing, colors, actions, spatial relations, artist/style tags, quality tags, language and explicit prompt weights. Clarify which attributes and actions belong to each subject, and make ambiguous references explicit only when the original supports that interpretation. Prefer concise visual clauses and recognizable anime tags where appropriate; retain meaningful existing tags. Do not introduce new subjects, props, colors, camera angles, backgrounds, artistic styles or quality modifiers. Do not resolve genuinely unspecified details by inventing them. Do not remove explicit constraints. If already clear, return it unchanged."""


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pair(original, enhanced):
    if any(not isinstance(t,str) or not t.strip() or len(t)>32000 for t in (original,enhanced)):
        raise ValueError("Semantic pairs require two nonblank prompts of at most 32,000 characters.")
    return dict(format=FORMAT,original=original,enhanced=enhanced,
                original_sha256=digest(original),enhanced_sha256=digest(enhanced))


def validated(row):
    value=row.get("semantic_pair")
    if not isinstance(value,dict) or value.get("format")!=FORMAT or row.get("rewrite_failed"):
        return None
    try:
        expected=pair(value.get("original"),value.get("enhanced"))
    except ValueError:
        return None
    if any(value.get(k)!=v for k,v in expected.items()):
        return None
    # A later ordinary edit/cleanup must not silently produce a stale pair.
    prepared=row.get("prepared_semantic_pair") is True
    if row.get("prompt")!=expected["original" if prepared else "enhanced"]:
        return None
    return expected


def student_row(row):
    value=validated(row)
    if value is None:
        return None
    out=dict(row,prompt=value["original"],semantic_pair=value,prepared_semantic_pair=True)
    # Filter and balance on the original prompt. Ratings/popularity describe
    # the original input, not the unverified teacher rewrite.
    for field in ("rating_bits","stats"):
        prior="rewrite_original_"+field
        if row.get("rewrite_changed") and prior in row:
            out[field]=row[prior]
    return out
