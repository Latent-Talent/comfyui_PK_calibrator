"""Unified Plato Key calibration extension. Legacy node ID preserved."""
from comfy_api.latest import io, ComfyExtension
from .runner import choices, clip_types, run, upstream
import sys
import json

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
                io.Combo.Input("source_clip_type", options=types, default="qwen_image" if "qwen_image" in types else types[0]),
                io.Combo.Input("quality", options=["quick test","production","extended","custom"], default="quick test"),
                io.Combo.Input("method", options=["ridge_lora","ridge","ridge_norm","procrustes","procrustes_norm","all"], default="ridge"),
                io.Int.Input("num_prompts", default=2000,min=20,max=50000,advanced=True),
                io.Int.Input("val_prompts", default=150,min=1,max=5000,advanced=True),
                io.Int.Input("batch_size", default=1,min=1,max=32),
                io.Int.Input("max_length", default=256,min=64,max=4096),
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
            ],
            outputs=[Key.Output(display_name="plato_key"),io.String.Output(display_name="key_path"),
                     io.String.Output(display_name="report"),io.String.Output(display_name="key_files"),
                     io.String.Output(display_name="calibration_log")])
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")
    @classmethod
    def execute(cls, **kwargs):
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

class LegacyCalibrator(io.ComfyNode):
    """Compatibility entry for the newer standalone wrapper's saved workflows."""
    @classmethod
    def define_schema(cls):
        names=choices()
        types=clip_types()
        return io.Schema(node_id="PlatoKeyCalibrator",display_name="Plato Key Calibrator (Legacy)",
            category="conditioning/plato keys",is_output_node=True,
            inputs=[
                io.Combo.Input("source_model",options=names),
                io.Combo.Input("target_model",options=names),
                io.Combo.Input("preset",options=["krea2","moss_image"]),
                io.Combo.Input("source_clip_type",options=types,default="qwen_image" if "qwen_image" in types else types[0]),
                io.Combo.Input("target_clip_type",options=clip_types(True),default="auto"),
                io.Int.Input("num_prompts",default=2000,min=20,max=100000),
                io.Int.Input("val_prompts",default=150,min=1,max=10000),
                io.Int.Input("batch_size",default=1,min=1,max=128),
                io.Int.Input("max_length",default=256,min=32,max=8192),
                io.Combo.Input("save_dtype",options=["fp16","bf16","fp32"]),
                io.Int.Input("seed",default=42,min=0,max=4294967295),
                io.String.Input("output_prefix",default="qwen38_27b_to_krea2"),
                io.String.Input("source_layers",default="auto"),
                io.String.Input("custom_prompts",default="",multiline=True),
                io.String.Input("prompts_file",default="",optional=True),
                io.String.Input("cache_directory",default="",optional=True),
                io.Boolean.Input("append_hf_prompts",default=False,optional=True),
            ],outputs=[io.String.Output(display_name="key_files"),io.String.Output(display_name="calibration_log")])
    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")
    @classmethod
    def execute(cls, source_model,target_model,output_prefix,**kwargs):
        paths,log,_=run(source=source_model,target=target_model,output_name=output_prefix,method="all",**kwargs)
        return io.NodeOutput(json.dumps([str(p) for p in paths.values()],indent=2),str(log))

class Extension(ComfyExtension):
    async def get_node_list(self):
        return [Calibrate,LegacyCalibrator]

async def comfy_entrypoint():
    return Extension()
