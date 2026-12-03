"""Local vision evaluation on the existing exclusive ComfyUI worker."""
import asyncio
import copy
import csv
import io
import json
import logging
import os
import random
import threading
import uuid
from pathlib import Path
from aiohttp import web
from server import PromptServer
from . import anima_benchmark_routes as benchmark, rewrite_jobs
from .update_gate import guarded
from .processing import anima_evaluation as protocol
import folder_paths

routes=PromptServer.instance.routes
log=logging.getLogger(__name__)
guard=threading.RLock()
lock=asyncio.Lock()
active=None
ACTIVE=("queued","running","stopping")

def snapshot():
    with guard:return copy.deepcopy(active["status"]) if active else {"status":"idle"}

def update(job,**changes):
    with guard:job["status"].update(changes)

def busy():
    return snapshot()["status"] in ACTIVE

def validate_config(raw):
    if not isinstance(raw,dict):raise ValueError("Invalid evaluator settings.")
    opts=rewrite_jobs.model_options()
    model=raw.get("model")
    clip_type=raw.get("clip_type","qwen_image")
    device=raw.get("device","default")
    if not isinstance(model,str) or model not in opts["models"] or clip_type not in opts["clip_types"] or device not in opts["devices"]:
        raise ValueError("Select an installed vision-capable LLM, CLIP type and device.")
    path=Path(folder_paths.get_full_path_or_raise("text_encoders",model)).resolve()
    stat=path.stat()
    return dict(model=model,clip_type=clip_type,device=device,
                max_questions=rewrite_jobs.number(raw,"max_questions",16,4,32),
                max_tokens=rewrite_jobs.number(raw,"max_tokens",2048,512,8192),
                identity=[str(path),stat.st_size,stat.st_mtime_ns],version=protocol.VERSION)

def sidecar(ident):
    if not isinstance(ident,str) or not benchmark.RUN_ID.fullmatch(ident):raise ValueError("Invalid benchmark ID.")
    root=benchmark.root()/".evaluation"
    root.mkdir(exist_ok=True)
    return root/(ident+".json")

def read_report(ident):
    path=sidecar(ident)
    with guard:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

def write_report(ident,report):
    path=sidecar(ident)
    with guard:
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(report,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        os.replace(temp,path)

def image_path(ident,ref):
    if ref.get("type")!="output" or ref.get("subfolder")!=f"pk_anima_benchmark/{ident}":
        raise ValueError("Image is not a saved benchmark output.")
    name=ref.get("filename")
    if not isinstance(name,str) or not name.endswith(".png") or Path(name).name!=name or "/" in name or "\\" in name:
        raise ValueError("Invalid image filename.")
    root=Path(folder_paths.get_output_directory()).resolve()
    path=(root/ref["subfolder"]/name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():raise ValueError("Invalid benchmark output path.")
    return path

def image_identity(path):
    st=path.stat()
    return [str(path),st.st_size,st.st_mtime_ns]

def load_image(path):
    from PIL import Image,ImageOps
    import numpy as np
    import torch
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        # Keep fine details at normal benchmark resolution, bound very large inputs.
        im.thumbnail((1536,1536),Image.Resampling.LANCZOS)
        return torch.from_numpy(np.asarray(im,dtype=np.float32).copy()/255.)[None]

def verify_vision(clip):
    import torch
    # Fail closed if the tokenizer ignores image inputs or if the native
    # transformer lacks a vision tower. Supports native Qwen VL/3.5 loaders.
    towers=[m for m in clip.cond_stage_model.modules() if getattr(m,"visual",None) is not None]
    if not towers:raise ValueError("Selected encoder has no supported native vision tower. Choose a full Qwen vision model.")
    tokens=clip.tokenize("Describe the image.",images=[torch.zeros(1,64,64,3)],min_length=1,thinking=False)
    def has_image(value):
        if isinstance(value,dict):
            return value.get("type")=="image" or any(has_image(v) for v in value.values())
        if isinstance(value,(tuple,list)):return any(has_image(v) for v in value)
        return False
    if not has_image(tokens):raise ValueError("Selected CLIP loader did not tokenize the supplied image. Choose a compatible vision loader.")

def call(clip,prompt,budget,parse,job,image=None):
    from comfy_extras.nodes_textgen import TextGenerateV2
    import comfy.model_management as mm
    last=None
    for attempt in range(2):
        if job["cancel"].is_set():raise InterruptedError("Evaluation stopped.")
        mm.throw_exception_if_processing_interrupted()
        result=TextGenerateV2.execute(clip=clip,prompt=prompt+("\nReturn complete valid JSON matching the requested schema." if attempt else ""),
            max_length=min(8192,budget*(attempt+1)),sampling_mode={"sampling_mode":"off"},thinking=False,
            use_default_template=True,mtp="off",system_prompt=protocol.SYSTEM,
            **({"images":{"image1":image}} if image is not None else {}))
        try:return parse(result[0])
        except ValueError as exc:last=exc
    raise ValueError(str(last))

def work(job):
    import torch
    import comfy.model_management as mm
    import comfy.utils as utils
    from nodes import CLIPLoader
    cfg=job["cfg"];ident=job["run"]["id"];rows=job["run"]["results"]
    prior=utils.PROGRESS_BAR_HOOK;worker=threading.get_ident()
    def private_progress(value,total,preview=None,*args,**kwargs):
        if threading.get_ident()==worker:
            mm.throw_exception_if_processing_interrupted();return
        if prior is not None:return prior(value,total,preview,*args,**kwargs)
    report=job["report"]
    try:
        update(job,status="running",message="Loading local vision evaluator…")
        utils.set_progress_bar_global_hook(private_progress)
        with torch.inference_mode():
            if job["cancel"].is_set():raise InterruptedError()
            current=Path(folder_paths.get_full_path_or_raise("text_encoders",cfg["model"])).resolve()
            if image_identity(current)!=cfg["identity"]:raise ValueError("Evaluator model file changed. Start evaluation again.")
            clip=CLIPLoader().load_clip(cfg["model"],type=cfg["clip_type"],device=cfg["device"])[0]
            verify_vision(clip)
            done=failed=0
            for row in rows:
                if row.get("status")!="complete":continue
                if job["cancel"].is_set():raise InterruptedError()
                plan_id=protocol.signature([report["signature"],row["original"]])
                requirements=report["plans"].get(plan_id)
                if requirements is None:
                    update(job,message=f"Building visual checklist for comparison {row['index']}…")
                    try:
                        requirements=call(clip,protocol.plan_prompt(row["original"],cfg["max_questions"]),cfg["max_tokens"],
                                          lambda s:protocol.parse_plan(s,cfg["max_questions"]),job)
                        report["plans"][plan_id]=requirements
                        write_report(ident,report)
                    except ValueError as exc:
                        for variant in row["images"]:
                            report["entries"][str(row["index"])+":"+variant]=dict(status="error",error="Checklist: "+str(exc))
                        failed+=len(row["images"]);done+=len(row["images"])
                        write_report(ident,report);update(job,done=done,failed=failed);continue
                variants=list(row["images"])
                random.Random(row["index"]).shuffle(variants)
                for variant in variants:
                    if job["cancel"].is_set():raise InterruptedError()
                    key=str(row["index"])+":"+variant
                    try:
                        path=image_path(ident,row["images"][variant])
                        image_id=image_identity(path)
                        cache=report["entries"].get(key,{})
                        if cache.get("status")!="complete" or cache.get("image_identity")!=image_id or cache.get("plan_id")!=plan_id:
                            update(job,message=f"Evaluating image {done+1}/{job['status']['total']}…")
                            judgment=call(clip,protocol.judge_prompt(requirements),cfg["max_tokens"],
                                          lambda s:protocol.parse_judgment(s,requirements),job,load_image(path))
                            if image_identity(path)!=image_id:raise ValueError("Benchmark image changed during evaluation; retry.")
                            report["entries"][key]=dict(status="complete",plan_id=plan_id,image_identity=image_id,
                                requirements=requirements,judgment=judgment,metrics=protocol.metrics(judgment))
                    except (ValueError,OSError) as exc:
                        report["entries"][key]=dict(status="error",error=str(exc)[:500]);failed+=1
                    done+=1
                    report["summary"]=protocol.aggregate(rows,report["entries"])
                    write_report(ident,report);update(job,done=done,failed=failed)
            update(job,status="partial" if failed else "complete",message="Evaluation finished; retry failed images if needed." if failed else "Evaluation complete.")
    except Exception as exc:
        if job["cancel"].is_set() or isinstance(exc,InterruptedError):update(job,status="cancelled",message="Evaluation stopped. Saved results retained.")
        else:
            log.exception("Anima evaluation failed")
            update(job,status="error",message=str(exc)[:800] or "Evaluator failed; see console.")
    finally:
        report["summary"]=protocol.aggregate(rows,report["entries"])
        try:write_report(ident,report)
        finally:
            if utils.PROGRESS_BAR_HOOK is private_progress:utils.set_progress_bar_global_hook(prior)

def submit(run,cfg,force=False):
    global active
    reservation=rewrite_jobs.reservation
    if reservation is None or reservation.busy() or busy():raise ValueError("GPU worker is reserved by another job.")
    if benchmark.running() or benchmark.downloading():raise ValueError("Wait for benchmark generation or downloads to finish.")
    total=sum(len(r["images"]) for r in run["results"] if r.get("status")=="complete")
    if not total:raise ValueError("No completed benchmark images to evaluate.")
    ident=run["id"];sig=protocol.signature(cfg)
    report=read_report(ident)
    if force or not report or report.get("signature")!=sig:
        report=dict(version=protocol.VERSION,signature=sig,config=cfg,plans={},entries={},summary={})
    token=uuid.uuid4().hex
    job=dict(run=copy.deepcopy(run),cfg=cfg,report=report,cancel=threading.Event(),
             status=dict(id=token,run_id=ident,status="queued",message="Waiting for native GPU worker.",done=0,failed=0,total=total))
    with guard:active=job
    try:reservation.submit(token,lambda:work(job),lambda exc:update(job,status="error",message=str(exc)[:800]))
    except Exception:
        update(job,status="error",message="Could not reserve GPU worker.");raise
    return snapshot()

@routes.get("/pk_calibrator/anima-benchmark/evaluation/status")
async def status(request):return web.json_response(snapshot())

@routes.post("/pk_calibrator/anima-benchmark/evaluation/start")
@guarded
async def start(request):
    async with lock:
        try:
            d=await request.json()
            if not isinstance(d,dict):raise ValueError("Invalid evaluator request.")
            run=benchmark.saved(d.get("id"))
            return web.json_response(submit(run,validate_config(d.get("config")),d.get("force") is True),status=202)
        except (ValueError,TypeError,OSError,RuntimeError) as exc:return web.json_response({"error":str(exc)},status=400)

@routes.post("/pk_calibrator/anima-benchmark/evaluation/stop")
async def stop(request):
    try:
        d=await request.json()
        with guard:
            job=active
            if not isinstance(d,dict) or not job or d.get("id")!=job["status"]["id"] or job["status"]["status"] not in ACTIVE:raise ValueError("No matching evaluation job.")
            job["cancel"].set();job["status"].update(status="stopping",message="Stopping evaluation…")
        if rewrite_jobs.reservation.cancel(job["status"]["id"])=="pending":update(job,status="cancelled",message="Evaluation stopped before loading.")
        return web.json_response(snapshot())
    except (ValueError,TypeError) as exc:return web.json_response({"error":str(exc)},status=400)

@routes.post("/pk_calibrator/anima-benchmark/evaluation/report")
async def report_route(request):
    try:
        d=await request.json();ident=d.get("id")
        benchmark.saved(ident)
        return web.json_response(read_report(ident) or {})
    except (ValueError,TypeError,AttributeError,OSError) as exc:return web.json_response({"error":str(exc)},status=400)

@routes.get("/pk_calibrator/anima-benchmark/evaluation/export/{ident}/{format}")
async def export(request):
    try:
        ident=request.match_info["ident"];fmt=request.match_info["format"]
        report=read_report(ident)
        if report is None:raise ValueError("No saved evaluation.")
        if fmt=="json":
            return web.Response(text=json.dumps(report,ensure_ascii=False,indent=2),content_type="application/json",
                                headers={"Content-Disposition":f'attachment; filename="anima-{ident}.json"'})
        if fmt!="csv":raise ValueError("Invalid export format.")
        out=io.StringIO();writer=csv.writer(out)
        writer.writerow(["comparison","variant","status","adherence_percent","coverage_percent","quality","yes","no","unknown"])
        for key,e in report["entries"].items():
            index,variant=key.split(":",1);m=e.get("metrics",{})
            writer.writerow([index,variant,e["status"]]+[m.get(k,"") for k in ("adherence","coverage","quality","yes","no","unknown")])
        return web.Response(text=out.getvalue(),content_type="text/csv",headers={"Content-Disposition":f'attachment; filename="anima-{ident}.csv"'})
    except (ValueError,OSError) as exc:return web.json_response({"error":str(exc)},status=400)
