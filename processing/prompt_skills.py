"""Bundled, versioned model-specific prompting skills. No runtime network calls."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "skills" / "anima"
DEFAULT = "anima-official-v2"
BASELINE = "anima-preservation-v1"
# Static allowlist: never resolve a path from a client-supplied skill ID.
FILES = {
    BASELINE: (),
    DEFAULT: ("prompting.md",),
    "anima-hybrid-v3": ("prompting.md", "hybrid.md", "examples.json"),
}

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def compose(base, skill=DEFAULT):
    if not isinstance(skill,str) or skill not in FILES:
        raise ValueError("Unknown Anima prompting skill.")
    blocks=[]
    for name in FILES[skill]:
        text=(ROOT/name).read_text(encoding="utf-8").strip()
        if name.endswith(".json"):
            examples=json.loads(text)
            text="Illustrative original/enhanced examples (formatting and binding only; never copy their content into the current prompt):\n"+json.dumps(examples,ensure_ascii=False)
        blocks.append(text)
    content="\n\n".join(blocks)
    instruction=base if not content else base+"\n\nMODEL-SPECIFIC REFERENCE (preservation instructions take precedence):\n"+content
    return instruction,dict(id=skill,skill_sha256=sha(content),instruction_sha256=sha(instruction))

def provenance(value):
    if not isinstance(value,dict) or set(value)!={"id","skill_sha256","instruction_sha256"}:
        raise ValueError("Invalid semantic rewrite provenance.")
    if not isinstance(value["id"],str) or not 1<=len(value["id"])<=100:
        raise ValueError("Invalid skill ID.")
    for key in ("skill_sha256","instruction_sha256"):
        h=value[key]
        if not isinstance(h,str) or len(h)!=64 or any(c not in "0123456789abcdef" for c in h):
            raise ValueError("Invalid skill digest.")
    return dict(value)
