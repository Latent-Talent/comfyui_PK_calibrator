"""Shared, lightweight architecture descriptions for calibration and inference."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Architecture:
    name: str
    label: str
    clip_type: str
    taps: int
    dimension: int
    flattened: bool

ARCHITECTURES={
    "krea2":Architecture("krea2","Krea 2","krea2",12,2560,True),
    "moss_image":Architecture("moss_image","MOSS-Image","qwen_image",1,4096,False),
}
TARGET_CHOICES=("Auto","Generic",*ARCHITECTURES)

def resolve_target(key,selection="Auto"):
    """Manual selection must agree with a known calibrated architecture."""
    declared=(key.meta.target_preset or "").strip().lower()
    if selection=="Auto":
        target=declared if declared in ARCHITECTURES else "Generic"
    elif selection=="Generic":
        target="Generic"
    elif selection in ARCHITECTURES:
        if declared in ARCHITECTURES and declared!=selection:
            raise ValueError("Key was calibrated for "+declared+", not "+selection+". Select a matching key.")
        target=selection
    else:
        raise ValueError("Unknown target architecture: "+str(selection))
    if target in ARCHITECTURES:
        arch=ARCHITECTURES[target]
        taps=key.weight.shape[0] if key.weight.ndim==3 else 1
        if key.weight.shape[-2]!=arch.dimension or taps!=arch.taps or bool(key.meta.flatten_layers)!=arch.flattened:
            raise ValueError(f"Key conditioning does not match {arch.label}: expected {arch.taps} x {arch.dimension}. Use a matching key or Generic for experimental overrides.")
    return target
