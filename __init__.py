"""Plato Key calibration extension."""
from comfy_api.latest import io, ComfyExtension
from .runner import choices, clip_types, run, upstream
import sys
import json
from .prompt_collector import NONE, set_names, resolve_set, library
from . import collector_routes, processing_routes, prepare_routes  # register HTTP routes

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
                io.Combo.Input("source", options=names, default=source),
                io.Combo.Input("target", options=names, default=target),
                io.Combo.Input("preset", options=["krea2","moss_image"], default="krea2"),
                io.Combo.Input("source_clip_type", options=types, default="qwen_image" if "qwen_image" in types else types[0],advanced=True),
                io.Combo.Input("quality", options=["quick test","production","extended","custom"], default="quick test"),
                io.Combo.Input("method", options=["ridge_lora","ridge","ridge_norm","procrustes","procrustes_norm","all"], default="ridge"),
                io.Int.Input("num_prompts", default=2000,min=20,max=50000,advanced=True),
                io.Int.Input("val_prompts", default=150,min=1,max=5000,advanced=True),
                io.Int.Input("batch_size", default=1,min=1,max=32,advanced=True),
                io.Int.Input("max_length", default=256,min=64,max=4096,advanced=True),
                io.Combo.Input("save_dtype", options=["fp16","bf16","fp32"], default="fp16",advanced=True),
                io.Int.Input("seed",default=42,min=0,max=2147483647,advanced=True),
                io.String.Input("output_name",default="",advanced=True),
                io.String.Input("source_layers",default="",advanced=True),
                io.Int.Input("lora_rank",default=64,min=1,max=512,advanced=True),
                io.Int.Input("lora_epochs",default=3,min=1,max=50,advanced=True),
                io.Float.Input("lora_lr",default=0.0001,min=0.000001,max=0.01,step=0.000001,advanced=True),
                io.Int.Input("lora_batch",default=256,min=16,max=4096,advanced=True),
                io.Combo.Input("lora_device",options=["auto","cuda","cpu"],default="auto",advanced=True),
                io.String.Input("custom_prompts",default="",multiline=True,advanced=True),
                io.Combo.Input("target_clip_type",options=clip_types(True),default="auto",advanced=True),
                io.String.Input("prompts_file",default="",advanced=True),
                io.String.Input("cache_directory",default="",advanced=True),
                io.String.Input("target_layers",default="",advanced=True),
                io.Boolean.Input("concat_source_layers",default=False,advanced=True),
                io.Boolean.Input("append_hf_prompts",default=False,optional=True,advanced=True),
                io.Combo.Input("prompt_set", options=set_names(), default=NONE, optional=True,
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
