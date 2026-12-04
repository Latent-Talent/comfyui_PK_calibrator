"""Shared, lightweight architecture descriptions for calibration and inference."""
from dataclasses import dataclass
from .format import KREA2_TAP_LAYERS, KREA2_TEMPLATE, MOSS_IMAGE_TEMPLATE
from . import flux3, anima, minimax_h3

@dataclass(frozen=True)
class ComfyPreset:
    name: str
    template: str
    strip_prompt: bool
    strip_prefix_mode: str
    target_layers: str | list[int]  # "last", int, or list[int]
    target_layer_norm: bool
    flatten_layers: bool
    suffix_tokens: int  # number of trailing assistant-turn tokens to align 1-to-1
    clip_type_target: str


COMFY_PRESETS: dict[str, ComfyPreset] = {
    "minimax_h3": ComfyPreset("minimax_h3", "", False, "", "last", False, False, 0, "minimax"),
    "anima": ComfyPreset("anima", "", False, "", "last", False, False, 0, "stable_diffusion"),
    "flux3": ComfyPreset("flux3",flux3.TEMPLATE,False,"",list(flux3.LAYERS),False,True,5,"flux3"),
    "krea2": ComfyPreset(
        name="krea2",
        template=KREA2_TEMPLATE,
        strip_prompt=False,
        strip_prefix_mode="krea2_user",
        target_layers=list(KREA2_TAP_LAYERS),
        target_layer_norm=False,
        flatten_layers=True,
        suffix_tokens=5,  # <|im_end|>, \n, <|im_start|>, assistant, \n
        clip_type_target="krea2",
    ),
    "moss_image": ComfyPreset(
        name="moss_image",
        template=MOSS_IMAGE_TEMPLATE,
        strip_prompt=True,
        strip_prefix_mode="",
        target_layers="last",
        target_layer_norm=True,
        flatten_layers=False,
        suffix_tokens=7,  # <|im_end|>, \n, <|im_start|>, assistant, \n, <think>, \n
        clip_type_target="qwen_image",
    ),
}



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
    "minimax_h3":Architecture("minimax_h3","MiniMax H3 Video (text only)","minimax",1,minimax_h3.DIM,False),
    "anima":Architecture("anima","Anima","stable_diffusion",1,anima.DIM,False),
    "flux3":Architecture("flux3","FLUX.3 (text only)","flux3",len(flux3.LAYERS),flux3.DIM,True),
}
TARGET_CHOICES=("Auto","Generic",*ARCHITECTURES)

if set(COMFY_PRESETS)!=set(ARCHITECTURES):
    raise RuntimeError("Calibration and inference architecture registry mismatch.")

def architecture_options(clip_types):
    return [{"value":name,"label":arch.label} for name,arch in ARCHITECTURES.items()
            if arch.clip_type in clip_types]

def validate_target_loader(preset,requested,clip_types):
    if preset not in ARCHITECTURES:
        raise ValueError("Unsupported calibration architecture.")
    native=ARCHITECTURES[preset].clip_type
    loader=native if requested=="auto" else requested
    if preset=="minimax_h3" and loader!="minimax":
        raise ValueError("H3 video calibration requires the native minimax target CLIP type.")
    if preset=="flux3" and loader!="flux3":
        raise ValueError("FLUX.3 calibration requires the native flux3 target CLIP type.")
    if loader not in clip_types:
        raise ValueError(f"Target CLIP type {loader!r} is unavailable in this ComfyUI installation.")
    return loader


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
    if target=="minimax_h3" and declared!="minimax_h3":
        raise ValueError("H3 requires a key calibrated with the MiniMax H3 video preset.")
    if declared=="minimax_h3" and target!="minimax_h3":
        raise ValueError("H3 video keys cannot bypass their text-only conditioning contract.")
    if target=="anima" and declared!="anima":
        raise ValueError("Anima requires a key calibrated with the Anima preset.")
    if target=="flux3" and declared!="flux3":
        raise ValueError("FLUX.3 requires a key calibrated with the FLUX.3 preset (including padding).")
    if target in ARCHITECTURES:
        arch=ARCHITECTURES[target]
        taps=key.weight.shape[0] if key.weight.ndim==3 else 1
        if key.weight.shape[-2]!=arch.dimension or taps!=arch.taps or bool(key.meta.flatten_layers)!=arch.flattened:
            raise ValueError(f"Key conditioning does not match {arch.label}: expected {arch.taps} x {arch.dimension}. Use a matching key or Generic for experimental overrides.")
    return target
