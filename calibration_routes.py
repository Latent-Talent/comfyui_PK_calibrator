"""Modal-only calibration using the shared exclusive native worker."""
import asyncio
from collections import deque
import json
import logging
import math
from pathlib import Path
import tempfile
import threading
import uuid

from aiohttp import web
from server import PromptServer
import comfy.model_management as mm
from . import runner, rewrite_jobs
from .prompt_collector import library, NONE

routes=PromptServer.instance.routes
lock=asyncio.Lock()
guard=threading.RLock()
active=None
log=logging.getLogger(__name__)
RUNNING={"queued","running","stopping","publishing"}
DEFAULTS=dict(source="",target="",preset="krea2",source_clip_type="qwen_image",
              target_clip_type="auto",quality="quick test",method="ridge",
              num_prompts=2000,val_prompts=150,batch_size=1,max_length=256,
              save_dtype="fp16",seed=42,output_name="",source_layers="",target_layers="",
              concat_source_layers=False,lora_rank=64,lora_epochs=3,lora_lr=0.0001,
              lora_batch=256,lora_device="auto",custom_prompts="",prompts_file="",
              cache_directory="",append_hf_prompts=False,prompt_set=NONE,execution_mode="native")
BOUNDS=dict(num_prompts=(20,50000),val_prompts=(1,5000),batch_size=(1,32),
            max_length=(64,4096),seed=(0,2147483647),lora_rank=(1,512),
            lora_epochs=(1,50),lora_lr=(0.000001,0.01),lora_batch=(16,4096))

def config(data):
    if not isinstance(data,dict): raise ValueError("Invalid calibration settings.")
    cfg=dict(DEFAULTS)
    for key,default in DEFAULTS.items():
        value=data.get(key,default)
        if key in BOUNDS:
            low,high=BOUNDS[key]
            types=(int,float) if key=="lora_lr" else (int,)
            if type(value) not in types or not low<=value<=high or not math.isfinite(value):
                raise ValueError("Invalid "+key+".")
        elif type(value) is not type(default):
            raise ValueError("Invalid "+key+".")
        elif isinstance(value,str) and len(value)>(512*1024 if key=="custom_prompts" else 4096):
            raise ValueError(key+" is too long.")
        cfg[key]=value
    models=runner.models()
    if cfg["source"] not in models or cfg["target"] not in models or models[cfg["source"]]==models[cfg["target"]]:
        raise ValueError("Select two different installed text encoder checkpoints.")
    for key,options in dict(preset=("krea2","moss_image"),method=(*runner.METHODS,"ridge_lora","all"),
                            quality=(*runner.QUALITY,"custom"),save_dtype=("fp16","bf16","fp32"),
                            source_clip_type=runner.clip_types(),target_clip_type=runner.clip_types(True),
                            lora_device=("auto","cuda","cpu"),execution_mode=("native","isolated")).items():
        if cfg[key] not in options: raise ValueError("Invalid "+key+".")
    selected=cfg.pop("prompt_set")
    rows=None
    if selected!=NONE:
        if cfg["custom_prompts"].strip() or cfg["prompts_file"].strip():
            raise ValueError("Select a saved set OR supply inline/file prompts.")
        lib=library()
        info=lib.describe(selected)
        rows=lib.rows(selected)
        if not rows: raise ValueError("Selected dataset is empty.")
        if info["kind"]=="prepared":
            meta=info["metadata"]
            cfg.update(quality="custom",num_prompts=meta["count"],val_prompts=meta["validation"],
                       append_hf_prompts=False,prepared=True)
    if cfg["custom_prompts"].strip() and cfg["prompts_file"].strip():
        raise ValueError("Choose either inline prompts or a prompt file.")
    n,v=runner.QUALITY.get(cfg["quality"],(cfg["num_prompts"],cfg["val_prompts"]))
    if not 0<v<=n//10: raise ValueError("Validation must be positive and no more than 10% of prompts.")
    runner.upstream()
    return cfg,rows,selected

def snapshot():
    with guard:
        if active is None:return {"status":"idle"}
        return dict(active["state"],lines=list(active["lines"]))

def update(job,**values):
    with guard:
        line=values.pop("line",None)
        if line is not None:job["lines"].append(line[:4000])
        job["state"].update(values)

def failed(job,exc):
    log.error("Calibration failed: %s",exc)
    update(job,status="cancelled" if job["cancel"].is_set() else "error",
           message="Calibration cancelled." if job["cancel"].is_set() else str(exc)[:1500])

def work(job):
    try:
        if job["cancel"].is_set():
            update(job,status="cancelled",message="Calibration cancelled.");return
        update(job,status="running",message="GPU worker reserved.")
        cfg=dict(job["cfg"])
        # Use a private snapshot, not the shared export filename. The input
        # cannot change if the dataset is deleted/replaced while queued.
        with tempfile.TemporaryDirectory(prefix="pk_calibrate_") as temp:
            if job["rows"] is not None:
                path=Path(temp)/"prompts.jsonl"
                with path.open("w",encoding="utf-8") as out:
                    for row in job["rows"]:
                        mm.throw_exception_if_processing_interrupted()
                        out.write(json.dumps(row,ensure_ascii=True,allow_nan=False)+"\n")
                cfg["prompts_file"]=str(path)
            def publishing():
                with guard:
                    if job["cancel"].is_set():raise RuntimeError("Calibration cancelled before publishing.")
                    mm.throw_exception_if_processing_interrupted()
                    update(job,status="publishing",message="Publishing completed key files.")
            def check():
                if job["cancel"].is_set():raise RuntimeError("Calibration cancelled.")
                mm.throw_exception_if_processing_interrupted()
            paths,log_path,report=runner.run(**cfg,on_event=lambda **kw:update(job,**kw),on_publish=publishing,check_cancel=check)
        chosen=paths["ridge" if cfg["method"]=="all" else cfg["method"]]
        update(job,status="complete",progress=100,message="Calibration complete.",key_path=str(chosen),
               key_files={k:str(v) for k,v in paths.items()},log_path=str(log_path),report=report[:200000])
    except Exception as exc:
        failed(job,exc)
        if not job["cancel"].is_set():log.exception("Calibration execution failed")
    finally:
        job["rows"]=None
        job["cfg"]=None

@routes.get("/pk_calibrator/calibrate/options")
async def options(request):
    def gather():
        lib=library()
        sets=[]
        for item in lib.info():
            if item.get("incomplete"):continue
            info=lib.describe(item["name"])
            row=dict(item,kind=info["kind"])
            if row["kind"]=="prepared":
                row["validation"]=info["metadata"].get("validation")
            sets.append(row)
        return dict(models=runner.choices(),clip_types=runner.clip_types(),target_types=runner.clip_types(True),
                    sets=sets,defaults=DEFAULTS)
    try:return web.json_response(await asyncio.to_thread(gather))
    except Exception:
        log.exception("Could not list calibration options")
        return web.json_response({"error":"Could not list calibration options. See ComfyUI console."},status=500)

@routes.get("/pk_calibrator/calibrate/status")
async def status(request):return web.json_response(snapshot())

@routes.post("/pk_calibrator/calibrate/start")
async def start(request):
    global active
    async with lock:
        gate=rewrite_jobs.reservation
        if gate is None:return web.json_response({"error":"Native worker reservation unavailable."},status=503)
        if gate.busy() or snapshot()["status"] in RUNNING:
            return web.json_response({"error":"Another GPU operation is active. Wait for it to finish or cancel it."},status=409)
        try:
            cfg,rows,selected=await asyncio.to_thread(config,await request.json())
            ident=uuid.uuid4().hex
            job=dict(cfg=cfg,rows=rows,cancel=threading.Event(),lines=deque(maxlen=120),
                     state=dict(id=ident,status="queued",progress=0,source=cfg["source"],target=cfg["target"],
                                prompt_set=selected,execution_mode=cfg["execution_mode"],message="Waiting for the current workflow to finish."))
            with guard:active=job
            try:gate.submit(ident,lambda:work(job),lambda exc:failed(job,exc))
            except RuntimeError:
                update(job,status="error",message="GPU worker is already reserved.")
                job["rows"]=job["cfg"]=None
                return web.json_response({"error":"GPU worker is already reserved."},status=409)
            return web.json_response(snapshot(),status=202)
        except (ValueError,TypeError,OSError,RuntimeError) as exc:
            return web.json_response({"error":str(exc)},status=400)

@routes.post("/pk_calibrator/calibrate/cancel")
async def cancel(request):
    data=await request.json()
    if not isinstance(data,dict):return web.json_response({"error":"Invalid cancellation request."},status=400)
    with guard:
        job=active
        if not job or job["state"]["status"] not in ("queued","running","stopping"):return web.json_response(snapshot())
        ident=job["state"]["id"]
        if data.get("id")!=ident:return web.json_response({"error":"Calibration job changed. Refresh status."},status=409)
        job["cancel"].set()
        update(job,status="stopping",message="Stopping calibration…")
    if rewrite_jobs.reservation.cancel(ident)=="pending":
        update(job,status="cancelled",message="Calibration cancelled before execution.")
        job["rows"]=job["cfg"]=None
    return web.json_response(snapshot())


@web.middleware
async def protect_monitor_mutation(request,handler):
    if request.method=="POST" and request.path in ("/aimdo/unload_all","/aimdo/unload_model","/aimdo/reset_watermark"):
        gate=rewrite_jobs.reservation
        if gate is not None and gate.busy():
            return web.json_response({"error":"Dataset Manager GPU operation is active. Cancel or wait before changing model residency."},status=409)
    return await handler(request)

# Custom extension initialization precedes aiohttp application startup.
# Never modify another extension's own module or route registration.
app=getattr(PromptServer.instance,"app",None)
if app is not None and not app.frozen:
    app.middlewares.append(protect_monitor_mutation)
else:
    log.warning("Could not install memory-monitor mutation guard; avoid manual unloading during Dataset Manager jobs.")
