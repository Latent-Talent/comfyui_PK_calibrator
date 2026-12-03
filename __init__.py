"""Plato Key calibration extension."""
from comfy_api.latest import io, ComfyExtension
from .runner import choices, clip_types, run, upstream
import sys
import json
from .prompt_collector import NONE, set_names, resolve_set, library
from . import collector_routes, processing_routes, prepare_routes  # register HTTP routes
from . import rewrite_jobs  # native worker reservation and HTTP routes

WEB_DIRECTORY = "./web"

Key = io.Custom("PLATO_KEY")

class Calibrate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = choices()
        source = next((n for n in names if "27b" in n.lower() and "qwen" in n.lower()), names[0])
        target = next((n for n in names if "4b" in n.lower() and "qwen" in n.lower()), names[0])
        types = clip_types()
        return io.Schema(
            node_id="plato_keys.CalibrateLocal",
            display_name="Calibrate Plato Key (Local Models)",
            category="conditioning/plato keys",
            is_output_node=True,
            inputs=[
                io.Combo.Input("source", tooltip="Larger or replacement text encoder checkpoint to align to the original target encoder.", options=names, default=source),
                io.Combo.Input("target", tooltip="Original text encoder checkpoint expected by the target diffusion architecture.", options=names, default=target),
                io.Combo.Input("preset", tooltip="Architecture-specific calibration template, hidden-state layers and normalization. Select the diffusion model's architecture.", options=["krea2","moss_image"], default="krea2"),
                io.Combo.Input("source_clip_type", tooltip="ComfyUI loader type for the source checkpoint. Must match its supported text-encoder architecture.", options=types, default="qwen_image" if "qwen_image" in types else types[0],advanced=True),
                io.Combo.Input("quality", tooltip="Quick test: 200 prompts / 20 validation; production: 2,000 / 150; extended: 10,000 / 500; custom: manual counts. Prepared datasets override these counts.", options=["quick test","production","extended","custom"], default="quick test"),
                io.Combo.Input("method", tooltip="Return ridge, normalized ridge, Procrustes, normalized Procrustes, or ridge with learned low-rank residual. Standard calibration exports all four closed-form keys; all returns ridge.", options=["ridge_lora","ridge","ridge_norm","procrustes","procrustes_norm","all"], default="ridge"),
                io.Int.Input("num_prompts", tooltip="Requested total prompt count in custom quality mode. Prepared datasets override this count. Legacy sampling may yield fewer.", default=2000,min=20,max=50000,advanced=True),
                io.Int.Input("val_prompts", tooltip="Requested held-out prompts in custom quality mode. Upstream caps validation at 10% of actual prompts. Prepared datasets override this count.", default=150,min=1,max=5000,advanced=True),
                io.Int.Input("batch_size", tooltip="Number of prompts encoded per batch. Larger batches may improve throughput but require more VRAM. Default 1.", default=1,min=1,max=32,advanced=True),
                io.Int.Input("max_length", tooltip="Maximum token sequence length used during calibration encoding. Longer prompts can be truncated; larger limits consume more memory.", default=256,min=64,max=4096,advanced=True),
                io.Combo.Input("save_dtype", tooltip="Output key tensor precision: FP16, BF16 or FP32. Affects key file size and numerical precision.", options=["fp16","bf16","fp32"], default="fp16",advanced=True),
                io.Int.Input("seed", tooltip="Controls reproducible legacy prompt sampling and residual training where supported. Prepared membership and split stay fixed.",default=42,min=0,max=2147483647,advanced=True),
                io.String.Input("output_name", tooltip="Optional safe filename prefix for exported keys. Leave blank to derive it from source, target and architecture.",default="",advanced=True),
                io.String.Input("source_layers", tooltip="Override source hidden-state taps: blank/auto, last, integer, or JSON list. Must match target tap layout unless concatenation is supported.",default="",advanced=True),
                io.Int.Input("lora_rank", tooltip="Rank of the learned residual projection for ridge_lora. Higher rank increases parameters and fitting cost.",default=64,min=1,max=512,advanced=True),
                io.Int.Input("lora_epochs", tooltip="Number of residual training epochs for ridge_lora. Higher values take longer and may overfit.",default=3,min=1,max=50,advanced=True),
                io.Float.Input("lora_lr", tooltip="Learning rate for ridge_lora residual training. Default 0.0001.",default=0.0001,min=0.000001,max=0.01,step=0.000001,advanced=True),
                io.Int.Input("lora_batch", tooltip="Token batch size for ridge_lora fitting. Larger batches may increase memory use.",default=256,min=16,max=4096,advanced=True),
                io.Combo.Input("lora_device", tooltip="Device for ridge_lora residual fitting. Auto uses CUDA if available, otherwise CPU.",options=["auto","cuda","cpu"],default="auto",advanced=True),
                io.String.Input("custom_prompts", tooltip="One custom prompt per line. Use only when no saved prompt set or file is selected.",default="",multiline=True,advanced=True),
                io.Combo.Input("target_clip_type", tooltip="Target text-encoder loader type. Auto uses the architecture preset's default.",options=clip_types(True),default="auto",advanced=True),
                io.String.Input("prompts_file", tooltip="Path to a local TXT or JSONL file on the ComfyUI server. Use only when no saved set or inline prompts are selected.",default="",advanced=True),
                io.String.Input("cache_directory", tooltip="Optional scratch directory for temporary calibration tensors. Choose a drive with sufficient space; this is not a persistent activation cache.",default="",advanced=True),
                io.String.Input("target_layers", tooltip="Override target hidden-state taps: blank/auto, last, integer, or JSON list.",default="",advanced=True),
                io.Boolean.Input("concat_source_layers", tooltip="Concatenate source layer activations into one projection for a compatible single-layer target. Not supported for the default Krea 2 layout.",default=False,advanced=True),
                io.Boolean.Input("append_hf_prompts", tooltip="Legacy mode: fill remaining prompt budget with Hugging Face prompts after custom and domain prompts. Ignored for prepared datasets.",default=False,optional=True,advanced=True),
                io.Combo.Input("prompt_set", tooltip="Select a shared library dataset. Prepared sets preserve exact prompt membership, count and validation split. Other sets use legacy sampling. Refresh to see recently saved sets.", options=set_names(), default=NONE, optional=True,
                               remote=io.RemoteOptions(route="/pk_calibrator/set_names", refresh_button=True)),
            ],
            outputs=[Key.Output(display_name="plato_key"),io.String.Output(display_name="key_path"),
                     io.String.Output(display_name="report"),io.String.Output(display_name="key_files"),
                     io.String.Output(display_name="calibration_log")])
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")
    @classmethod
    def validate_inputs(cls, prompt_set=NONE):
        try:
            if prompt_set != NONE:
                if not library().exists(prompt_set):
                    raise ValueError("Saved prompt set does not exist: " + prompt_set)
            return True
        except ValueError as exc:
            return str(exc)

    @classmethod
    def execute(cls, prompt_set=NONE, **kwargs):
        if prompt_set != NONE:
            if kwargs.get("custom_prompts", "").strip() or kwargs.get("prompts_file", "").strip():
                raise ValueError("Select a saved prompt set OR provide inline/file prompts, not both.")
            kwargs["prompts_file"] = str(resolve_set(prompt_set))
            info = library().describe(prompt_set)
            if info["kind"] == "prepared":
                meta = info["metadata"]
                kwargs.update(quality="custom", num_prompts=meta["count"], val_prompts=meta["validation"],
                              append_hf_prompts=False, prepared=True)
        paths, log, report=run(**kwargs)
        method=kwargs.get("method","ridge")
        chosen=paths["ridge" if method=="all" else method]
        root=str(upstream())
        if root not in sys.path:
            sys.path.insert(0,root)
        from plato_keys.format import load_key
        key=load_key(chosen)
        return io.NodeOutput(key,str(chosen),key.summary()+"\n"+report,
                             json.dumps([str(p) for p in paths.values()],indent=2),str(log))

class Extension(ComfyExtension):
    async def get_node_list(self):
        return [Calibrate]

async def comfy_entrypoint():
    return Extension()

from . import review_routes  # read-only dataset browsing
