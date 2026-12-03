"""Versioned Anima student/teacher prompt pairs; no model dependencies."""
import hashlib
from .prompt_skills import provenance

FORMAT = "anima-semantic-v1"
INSTRUCTION = """Rewrite the original prompt for Anima image generation to improve literal visual adherence through clearer organization and explicit attribute binding. This is a lossless semantic rewrite, NOT a summary, a shorter caption, a creative expansion, or a conversion of the entire prompt to tags. Completeness and fidelity take priority over brevity.

1. Before rewriting, silently inventory every distinct detail and constraint in the original, including details that occur only once, in prose, or in a trailing tag list. Preserve them all, even if they seem minor, redundant with the overall concept, or unlikely to affect the image.
2. Preserve each subject's identity, count, age or age range, physical appearance, body and facial features, hair, expression, gaze, mouth state, pose, orientation, clothing (including layers, sleeves, colors, materials and patterns), footwear, accessories, actions, interactions and spatial relationships. Preserve objects, their counts and attributes, setting, background, composition, framing, camera angle, lighting, color palette, textures, medium, artistic techniques and style. This list is illustrative, not exhaustive.
3. Keep existing explicit tags, artist names, character names, quality and score tags, style modifiers, negative constraints, prompt weights and other meaningful prompt syntax intact. Do not substitute a general description for a more specific tag or discard tags merely because similar information appears in prose. Preserve meaningful tag order, emphasis and weighted expressions. Keep the original language.
4. Improve clarity by grouping related details, explicitly identifying which subject owns each attribute or performs each action, and making supported spatial relationships easy to understand. Use precise visual language. Keep a mix of tags and natural-language description when present in the original; do not force a uniform tag-only or prose-only format.
5. Remove only genuinely redundant unweighted prose that adds no distinct meaning, specificity, constraint or emphasis. Never merge different details into a less specific phrase. There is no target length: the result may be shorter, equal in length or longer as needed. If a shorter rewrite would lose information, keep the detail. If clarification would require guessing, preserve the original wording. Preserve conflicting or ambiguous specifications rather than silently choosing one, inventing a resolution, or dropping either.
6. Do not add unspecified subjects, objects, actions, relationships, physical features, clothing, accessories, scene details, camera settings, style or quality modifiers. Do not strengthen, weaken or reinterpret a constraint beyond what the original explicitly supports.
7. Before returning the result, silently compare the rewrite against the original detail by detail. Restore every omitted attribute, tag, modifier, constraint and relationship, and remove unsupported additions. If a reliable improvement cannot be made without losing or changing information, return the original unchanged.

Return only the rewritten prompt in the required JSON response format. Do not output your inventory, analysis, checklist or explanations."""


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pair(original, enhanced, skill=None):
    if any(not isinstance(t,str) or not t.strip() or len(t)>32000 for t in (original,enhanced)):
        raise ValueError("Semantic pairs require two nonblank prompts of at most 32,000 characters.")
    result=dict(format=FORMAT,original=original,enhanced=enhanced,
                original_sha256=digest(original),enhanced_sha256=digest(enhanced))
    if skill is not None:result["skill"]=provenance(skill)
    return result


def validated(row):
    value=row.get("semantic_pair")
    if not isinstance(value,dict) or value.get("format")!=FORMAT or row.get("rewrite_failed"):
        return None
    try:
        expected=pair(value.get("original"),value.get("enhanced"),value.get("skill"))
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
        prior="semantic_student_"+field
        out.pop(field,None)
        if prior in row:out[field]=row[prior]
    return out
