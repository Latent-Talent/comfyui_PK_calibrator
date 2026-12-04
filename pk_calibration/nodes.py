# Adapted from Nynxz/ComfyUI-PlatoKeys (e1934bfe232759e26c27c4775f59443cbd6932ff), Apache-2.0.
# Maintained locally by comfyui_PK_calibrator; see LICENSE and THIRD_PARTY.md.
"""ComfyUI V3 nodes for Plato Key Calibrator.

Three composable nodes:
  - `Load Plato Key`: loads a `.safetensors` key from `ComfyUI/models/plato_keys/` or the pack's
    `keys/` folder, caching it by path + mtime and exposing a readable metadata/metrics summary.
  - `Plato Key Encode`: drop-in replacement for `CLIPTextEncode` that honors the key's calibrated
    layer and chat template (so stock `CLIPLoader` + `qwen3.5_2b` works out of the box for
    MOSS-Image without modifying ComfyUI core), then projects conditioning into target space.
  - `Apply Plato Key`: transforms any existing `CONDITIONING` wire directly (for custom encode
    pipelines, region/layout nodes, or encoders whose stock `CLIPTextEncode` already matches).
"""

from __future__ import annotations

import os
from functools import lru_cache

from comfy_api.latest import ComfyExtension, io

from .apply import NORM_MATCH_MODES, NORM_MATCH_OFF, apply_conditioning, compare_conditioning
from .encode import encode_with_key, patch_clip_with_key
from .format import PlatoKey, discover_keys, load_key, resolve_key_path
from .math import compose_keys
from .registry import TARGET_CHOICES, resolve_target

CATEGORY = "conditioning/Plato Key Calibrator"
NAMESPACE = "pk_calibrator"
NO_KEYS_LABEL = "(no keys found)"

PlatoKeyType = io.Custom("PK_CALIBRATOR_KEY")


@lru_cache(maxsize=8)
def _load_cached(path_str: str, mtime_ns: int) -> PlatoKey:
    del mtime_ns  # part of cache key for automatic reload on overwrite
    return load_key(path_str)


def _load_by_name(key_name: str) -> PlatoKey:
    path = resolve_key_path(key_name)
    stat = os.stat(path)
    return _load_cached(str(path), stat.st_mtime_ns)


def _available_key_names() -> list[str]:
    names = sorted(discover_keys().keys())
    return names if names else [NO_KEYS_LABEL]


class PlatoKeyLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        options = _available_key_names()
        return io.Schema(
            node_id=f"{NAMESPACE}.Load",
            display_name="Load Plato Key (Calibrator)",
            category=CATEGORY,
            description=(
                "Loads a closed-form PlatoKey (.safetensors) cross-encoder alignment map from "
                "ComfyUI/models/plato_keys/ or this extension's keys/."
            ),
            inputs=[
                io.Combo.Input(
                    "key_name",
                    options=options,
                    default=options[0],
                    tooltip="Calibrated .safetensors PlatoKey file.",
                ),
            ],
            outputs=[
                PlatoKeyType.Output(display_name="plato_key"),
                io.String.Output(
                    display_name="info",
                    tooltip="Source/target models, method, dimensions, and held-out calibration metrics.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, key_name: str) -> str:
        try:
            path = resolve_key_path(key_name)
            st = os.stat(path)
            return f"{path}:{st.st_mtime_ns}:{st.st_size}"
        except Exception:
            return str(key_name)

    @classmethod
    def execute(cls, key_name: str) -> io.NodeOutput:
        key = _load_by_name(key_name)
        return io.NodeOutput(key, key.summary())


class PlatoKeyEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=f"{NAMESPACE}.Encode",
            display_name="Plato Key Encode (Calibrator)",
            category=CATEGORY,
            description=(
                "Encodes a prompt with the source CLIP/text encoder using the key's calibrated "
                "hidden layer and chat template, then projects the conditioning into the target "
                "encoder's space (e.g. Qwen3.5-2B -> Qwen3.5-9B for MOSS-Image)."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip="Source text encoder (e.g. qwen3.5_2b_bf16 loaded with stock CLIPLoader).",
                ),
                PlatoKeyType.Input("plato_key"),
                io.String.Input("text", multiline=True, dynamic_prompts=True),
                io.Float.Input(
                    "contrast",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Scales deviation from the target mean mu_y. 1.0 = exact calibrated map.",
                ),
                io.Float.Input(
                    "scale_multiplier",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Global output magnitude multiplier. 1.0 = exact calibrated scale.",
                ),
                io.Combo.Input(
                    "norm_match",
                    options=list(NORM_MATCH_MODES),
                    default=NORM_MATCH_OFF,
                    advanced=True,
                    tooltip="Optional norm correction: 'off' uses the calibrated map verbatim; "
                    "'target_rms' matches overall RMS to the calibrated target RMS; "
                    "'preserve_source_norm' keeps each token's input L2 norm.",
                ),
                io.Boolean.Input(
                    "honor_key_template",
                    default=True,
                    advanced=True,
                    tooltip="Format the prompt with the chat template stored in the key metadata "
                    "(e.g. MOSS-Image's open-<think> template). Leave enabled for MOSS-Image.",
                ),
                io.Boolean.Input(
                    "honor_key_layer",
                    default=True,
                    advanced=True,
                    tooltip="Extract the exact hidden layer stored in the key metadata (e.g. "
                    "'last' for MOSS-Image instead of Qwen3.5's default layer -2).",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        plato_key: PlatoKey,
        text: str,
        contrast: float = 1.0,
        scale_multiplier: float = 1.0,
        norm_match: str = NORM_MATCH_OFF,
        honor_key_template: bool = True,
        honor_key_layer: bool = True,
    ) -> io.NodeOutput:
        conditioning = encode_with_key(
            clip,
            text,
            plato_key,
            contrast=contrast,
            scale_multiplier=scale_multiplier,
            norm_match=norm_match,
            honor_key_template=honor_key_template,
            honor_key_layer=honor_key_layer,
        )
        return io.NodeOutput(conditioning)


class PlatoKeyApply(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=f"{NAMESPACE}.Apply",
            display_name="Apply Plato Key (Calibrator)",
            category=CATEGORY,
            description=(
                "Projects an existing CONDITIONING wire from a source text encoder's space into "
                "a target text encoder's space using a loaded PlatoKey."
            ),
            inputs=[
                io.Conditioning.Input("conditioning"),
                PlatoKeyType.Input("plato_key"),
                io.Float.Input(
                    "contrast",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Scales deviation from the target mean mu_y. 1.0 = exact calibrated map.",
                ),
                io.Float.Input(
                    "scale_multiplier",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Global output magnitude multiplier. 1.0 = exact calibrated scale.",
                ),
                io.Combo.Input(
                    "norm_match",
                    options=list(NORM_MATCH_MODES),
                    default=NORM_MATCH_OFF,
                    advanced=True,
                    tooltip="Optional norm correction after projection.",
                ),
                io.Boolean.Input(
                    "transform_pooled",
                    default=True,
                    advanced=True,
                    tooltip="Also transform pooled_output when the key includes a pooled map.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning"),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning,
        plato_key: PlatoKey,
        contrast: float = 1.0,
        scale_multiplier: float = 1.0,
        norm_match: str = NORM_MATCH_OFF,
        transform_pooled: bool = True,
    ) -> io.NodeOutput:
        mapped = apply_conditioning(
            conditioning,
            plato_key,
            contrast=contrast,
            scale_multiplier=scale_multiplier,
            norm_match=norm_match,
            transform_pooled=transform_pooled,
        )
        return io.NodeOutput(mapped)


class PlatoKeyPatchCLIP(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=f"{NAMESPACE}.PatchCLIP",
            display_name="Patch CLIP (Plato Key) (Calibrator)",
            category=CATEGORY,
            description=(
                "Clones a CLIP text encoder and wraps its tokenize/encode path with a PlatoKey so "
                "any downstream CLIP node (Visual Fusion, Layout Apply, Regions, CLIPTextEncode, "
                "TextEncodeQwenImageEditPlus, etc.) transparently outputs target-space conditioning."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip="Source text encoder (e.g. qwen3.5_2b or qwen3.5_9b).",
                ),
                PlatoKeyType.Input("plato_key"),
                io.Float.Input(
                    "contrast",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Scales deviation from the target mean mu_y. 1.0 = exact calibrated map.",
                ),
                io.Float.Input(
                    "scale_multiplier",
                    default=1.0,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Global output magnitude multiplier. 1.0 = exact calibrated scale.",
                ),
                io.Combo.Input(
                    "norm_match",
                    options=list(NORM_MATCH_MODES),
                    default=NORM_MATCH_OFF,
                    advanced=True,
                    tooltip="Optional norm correction after projection.",
                ),
                io.Boolean.Input(
                    "honor_key_template",
                    default=True,
                    advanced=True,
                    tooltip="Apply the key's chat template (when input isn't already templated) and "
                    "prefix stripping (e.g. Krea 2's system+user prefix strip).",
                ),
                io.Boolean.Input(
                    "honor_key_layer",
                    default=True,
                    advanced=True,
                    tooltip="Extract the key's calibrated hidden layer(s) (e.g. 12-layer stack for "
                    "Krea 2 or 'last' for MOSS-Image).",
                ),
            ],
            outputs=[
                io.Clip.Output(display_name="clip"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        plato_key: PlatoKey,
        contrast: float = 1.0,
        scale_multiplier: float = 1.0,
        norm_match: str = NORM_MATCH_OFF,
        honor_key_template: bool = True,
        honor_key_layer: bool = True,
    ) -> io.NodeOutput:
        patched = patch_clip_with_key(
            clip,
            plato_key,
            contrast=contrast,
            scale_multiplier=scale_multiplier,
            norm_match=norm_match,
            honor_key_template=honor_key_template,
            honor_key_layer=honor_key_layer,
        )
        return io.NodeOutput(patched)


class PlatoKeyCompose(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=f"{NAMESPACE}.Compose",
            display_name="Compose Plato Keys (Hub) (Calibrator)",
            category=CATEGORY,
            description=(
                "Analytically composes two PlatoKeys (A -> Hub and Hub -> B) into a single "
                "zero-overhead A -> B PlatoKey via W = W_2 W_1."
            ),
            inputs=[
                PlatoKeyType.Input("key_a_to_hub", tooltip="First key mapping Source A -> Hub."),
                PlatoKeyType.Input("key_hub_to_b", tooltip="Second key mapping Hub -> Target B."),
            ],
            outputs=[
                PlatoKeyType.Output(display_name="plato_key"),
                io.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, key_a_to_hub: PlatoKey, key_hub_to_b: PlatoKey) -> io.NodeOutput:
        composed = compose_keys(key_a_to_hub, key_hub_to_b)
        return io.NodeOutput(composed, composed.summary())


class PlatoKeyCompare(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id=f"{NAMESPACE}.Compare",
            display_name="Compare Conditioning (Plato Key) (Calibrator)",
            category=CATEGORY,
            description=(
                "Diagnostic node: compares a PlatoKey-mapped CONDITIONING against a native target "
                "CONDITIONING on the same prompt (shape, RMS, attention-sink token 0, per-token cosine, rel L2)."
            ),
            inputs=[
                io.Conditioning.Input("cond_mapped"),
                io.Conditioning.Input("cond_target"),
            ],
            outputs=[
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(cls, cond_mapped, cond_target) -> io.NodeOutput:
        report = compare_conditioning(cond_mapped, cond_target)
        print(f"[PlatoKeys Compare]\n{report}")
        return io.NodeOutput(report)



class PKDirectPatchCLIP(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        options=_available_key_names()
        return io.Schema(
            node_id=f"{NAMESPACE}.PatchCLIPDirect",
            display_name="Plato Key — Patch CLIP (Calibrator)",
            category=CATEGORY,
            description="Load a calibrated key and patch the source CLIP without loading the target encoder.",
            inputs=[
                io.Clip.Input("clip"),
                io.Combo.Input("key_name",options=options,default=options[0]),
                io.Combo.Input("target_architecture",options=list(TARGET_CHOICES),default="Auto",
                               tooltip="Auto uses the key metadata; Generic permits experimental legacy layouts."),
                io.Float.Input("contrast",default=1.0,min=0.0,max=3.0,step=0.05,advanced=True),
                io.Float.Input("scale_multiplier",default=1.0,min=0.0,max=3.0,step=0.05,advanced=True),
                io.Combo.Input("norm_match",options=list(NORM_MATCH_MODES),default=NORM_MATCH_OFF,advanced=True),
            ],
            outputs=[io.Clip.Output(display_name="clip"),io.String.Output(display_name="info")],
        )

    @classmethod
    def fingerprint_inputs(cls, key_name, **kwargs):
        return PlatoKeyLoad.fingerprint_inputs(key_name)

    @classmethod
    def execute(cls,clip,key_name,target_architecture="Auto",contrast=1.0,scale_multiplier=1.0,norm_match=NORM_MATCH_OFF):
        key=_load_by_name(key_name)
        target=resolve_target(key,target_architecture)
        patched=patch_clip_with_key(clip,key,contrast=contrast,scale_multiplier=scale_multiplier,norm_match=norm_match)
        return io.NodeOutput(patched,"Target: "+target+"\n"+key.summary())


class AnimaSemanticTeacher(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=f"{NAMESPACE}.AnimaSemanticTeacher",
            display_name="Anima Semantic Teacher Compare (Experimental)",
            category=CATEGORY,
            description="Compare native original, native enhanced and enhanced Qwen states with original T5 queries. Use the same native Anima model and fixed seed for each output.",
            inputs=[io.Clip.Input("native_anima_clip"),
                    io.String.Input("original",multiline=True,dynamic_prompts=False),
                    io.String.Input("enhanced",multiline=True,dynamic_prompts=False)],
            outputs=[io.Conditioning.Output(display_name="native_original"),
                     io.Conditioning.Output(display_name="native_enhanced"),
                     io.Conditioning.Output(display_name="shared_query"),
                     io.String.Output(display_name="info")])

    @classmethod
    def execute(cls,native_anima_clip,original,enhanced):
        from .anima_semantic import native_variants,native_parts
        a,b,c=native_variants(native_anima_clip,original,enhanced)
        h1,i1,_=native_parts(a)
        h2,i2,_=native_parts(b)
        report=f"Original: {h1.shape[1]} Qwen / {i1.numel()} T5 tokens. Enhanced: {h2.shape[1]} Qwen / {i2.numel()} T5 tokens. Shared query: enhanced Qwen / original T5. Image comparisons required."
        return io.NodeOutput(a,b,c,report)


class AnimaBenchmarkModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=f"{NAMESPACE}.AnimaBenchmarkModel",
                         display_name="Anima Benchmark Model Check",category=CATEGORY,
                         inputs=[io.Model.Input("model")],outputs=[io.Model.Output()])

    @classmethod
    def execute(cls,model):
        from comfy.ldm.anima.model import Anima
        if not isinstance(getattr(model.model,"diffusion_model",None),Anima):
            raise ValueError("Benchmark requires a native Anima diffusion model.")
        return io.NodeOutput(model)


from ..prompt_set_node import LoadPromptSet

NODES = [LoadPromptSet, AnimaBenchmarkModel, PKDirectPatchCLIP, PlatoKeyLoad, PlatoKeyCompose, PlatoKeyPatchCLIP, PlatoKeyEncode, PlatoKeyApply, PlatoKeyCompare, AnimaSemanticTeacher]


class PlatoKeysExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> ComfyExtension:
    return PlatoKeysExtension()
