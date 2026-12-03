"""Application-wide dataset rewriting with exclusive native-worker reservation."""
import asyncio
from collections import deque
import math
import threading
import time
import uuid
from aiohttp import web
from server import PromptServer
import logging
import torch
import comfy.model_management as mm
import comfy.utils as comfy_utils
from .worker_reservation import WorkerReservation
from .processing.datasets import save
from .processing.pipeline import summary
from .processing.scope import scoped_process
from .processing.rewrite import SYSTEM,user_message,parse_result,derived
from .prompt_collector import library

routes=PromptServer.instance.routes
lock=asyncio.Lock()
guard=threading.RLock()
active=None
TERMINAL={"complete","error","cancelled","idle"}
log=logging.getLogger(__name__)
reservation=None
try:
    # Custom nodes are initialized before the native prompt worker starts.
    reservation=WorkerReservation(PromptServer.instance.prompt_queue,mm.interrupt_current_processing)
except Exception:
    log.exception("Dataset Manager could not reserve the native worker; LLM rewriting is unavailable")

def model_options():
    from nodes import CLIPLoader
    schema=CLIPLoader.INPUT_TYPES()
    return {"models":sorted(schema["required"]["clip_name"][0]),
            "clip_types":list(schema["required"]["type"][0]),
            "devices":list(schema.get("optional",{}).get("device",(["default"],))[0])}

def number(raw,key,default,lo,hi,integer=True):
    v=raw.get(key,default)
    if type(v) not in ((int,) if integer else (float,int)) or not lo<=v<=hi or not math.isfinite(v):
        raise ValueError("Invalid "+key+".")
    return v

def prepare(data):
    if not isinstance(data,dict) or not isinstance(data.get("llm"),dict):
        raise ValueError("Invalid LLM processing request.")
    raw=data["llm"]; opts=model_options()
    cfg={k:raw.get(k,d) for k,d in (("model",""),("clip_type",""),("device","default"),("mtp","auto"),("failure","abort"))}
    if cfg["model"] not in opts["models"] or cfg["clip_type"] not in opts["clip_types"] or cfg["device"] not in opts["devices"]:
        raise ValueError("Choose an installed LLM, compatible CLIP type and device.")
    if cfg["mtp"] not in ("auto","off","2","3","4","5") or cfg["failure"] not in ("abort","keep"):
        raise ValueError("Invalid generation settings.")
    instruction=raw.get("instruction")
    if not isinstance(instruction,str) or not instruction.strip() or len(instruction)>12000:
        raise ValueError("Enter an edit instruction (up to 12,000 characters).")
    cfg.update(instruction=instruction.strip(),max_tokens=number(raw,"max_tokens",512,32,8192),
               temperature=number(raw,"temperature",0.5,0,2,False),seed=number(raw,"seed",42,0,2147483647),
               preview_count=number(raw,"preview_count",5,1,20),previous_count=number(raw,"previous_count",0,0,20))
    mode=data.get("mode"); name=data.get("output_name","")
    if mode not in ("preview","save"): raise ValueError("Invalid rewrite mode.")
    if mode=="save":
        if not isinstance(name,str) or not name.strip(): raise ValueError("Enter a new set name.")
        name=name.strip()
        if library().exists(name): raise ValueError("Output set already exists. Choose a new name.")
    rows,report=scoped_process(data)
    if not rows: raise ValueError("No prompts remain after CPU processing.")
    if mode=="preview": rows=rows[:cfg["preview_count"]]
    return dict(cfg=cfg,rows=rows,report=report,mode=mode,name=name,sources=data.get("sets",[]))

def snapshot():
    with guard:
        return dict(active["state"]) if active else {"status":"idle"}

def update(job,**changes):
    with guard: job["state"].update(changes)

def finish(job,status,message,**changes):
    with guard:
        job["state"].update(status=status,message=message,**changes)
        job["rows"]=None
        job["cfg"]=None

def run_job(job,clip):
    from comfy_extras.nodes_textgen import TextGenerateV2
    cfg=job["cfg"]; rows=job["rows"]; output=[]; examples=[]
    recent=deque(maxlen=cfg["previous_count"])
    changed=failed=0; started=time.monotonic()
    try:
        update(job,status="running",message="GPU worker reserved · rewriting prompts.")
        for index,row in enumerate(rows):
            if job["cancel"].is_set():
                finish(job,"cancelled","Cancelled; no set saved."); return
            mm.throw_exception_if_processing_interrupted()
            original=row["prompt"]
            sampling={"sampling_mode":"off"} if cfg["temperature"]==0 else {
                "sampling_mode":"on","temperature":cfg["temperature"],"top_k":40,"top_p":0.95,
                "min_p":0.05,"repetition_penalty":1.05,"presence_penalty":0.0,
                "seed":(cfg["seed"]+index)%2**32}
            result=TextGenerateV2.execute(clip=clip,
                prompt=user_message(cfg["instruction"],original,recent,cfg["previous_count"]),
                max_length=cfg["max_tokens"],sampling_mode=sampling,thinking=False,
                use_default_template=True,mtp=cfg["mtp"],system_prompt=SYSTEM)
            if job["cancel"].is_set():
                finish(job,"cancelled","Cancelled; no set saved."); return
            try:
                modified=parse_result(result[0])
                recent.append(modified)
            except ValueError as exc:
                failed+=1
                if cfg["failure"]=="abort":
                    finish(job,"error",f"Prompt {index+1}: {exc} Try more output tokens or another model. No set saved.",failed=failed)
                    return
                modified=original
            changed+=modified!=original
            output.append(derived(row,modified))
            if len(examples)<(cfg["preview_count"] if job["mode"]=="preview" else 5):
                examples.append({"before":original,"after":modified})
            update(job,done=index+1,changed=changed,failed=failed,examples=list(examples),
                   elapsed=round(time.monotonic()-started,1))
        with guard:
            if job["cancel"].is_set():
                finish(job,"cancelled","Cancelled; no set saved."); return
            update(job,status="saving",message="Finalizing dataset.")
        if job["mode"]=="save":
            report=dict(job["report"],llm=cfg,rewrite_count=len(output),rewrite_changed=changed,
                        rewrite_failed=failed,after_rewrite=summary(output))
            save(job["name"],output,report,job["sources"])
        finish(job,"complete","Saved." if job["mode"]=="save" else "Preview complete; no set saved.",
               saved=job["name"] if job["mode"]=="save" else None)
    except Exception:
        if job["cancel"].is_set():
            finish(job,"cancelled","Cancelled; no set saved.")
        else:
            finish(job,"error","Native generation or save failed. See ComfyUI console.")
            raise

def reserved_work(job):
    """Use the same worker and native loader as workflows, without executing a graph."""
    cfg=job["cfg"]
    worker_id=threading.get_ident()
    prior=comfy_utils.PROGRESS_BAR_HOOK

    def private_progress(value,total,preview=None,*args,**kwargs):
        if threading.get_ident()==worker_id:
            # Preserve cancellation checks without emitting progress tagged
            # with the server's stale last_prompt_id / last_node_id.
            mm.throw_exception_if_processing_interrupted()
            return
        if prior is not None:
            return prior(value,total,preview,*args,**kwargs)

    try:
        if job["cancel"].is_set():
            finish(job,"cancelled","Cancelled; no set saved."); return
        update(job,status="running",message="GPU worker reserved · loading text encoder.")
        comfy_utils.set_progress_bar_global_hook(private_progress)
        from nodes import CLIPLoader
        with torch.inference_mode():
            mm.throw_exception_if_processing_interrupted()
            clip=CLIPLoader().load_clip(cfg["model"],type=cfg["clip_type"],device=cfg["device"])[0]
            run_job(job,clip)
    finally:
        # Avoid replacing a hook installed concurrently by another extension.
        if comfy_utils.PROGRESS_BAR_HOOK is private_progress:
            comfy_utils.set_progress_bar_global_hook(prior)


def reservation_error(job,exc):
    if job["state"]["status"] not in TERMINAL:
        finish(job,"cancelled" if job["cancel"].is_set() else "error",
               "Cancelled; no set saved." if job["cancel"].is_set() else
               "Native model loading or generation failed. See ComfyUI console.")

@routes.get("/pk_calibrator/rewrite/models")
async def models_route(request): return web.json_response(model_options())

@routes.get("/pk_calibrator/rewrite/status")
async def status_route(request): return web.json_response(snapshot())

@routes.post("/pk_calibrator/rewrite/start")
async def start_route(request):
    global active
    async with lock:
        if snapshot()["status"] not in TERMINAL:
            return web.json_response({"error":"An LLM rewrite is already active."},status=409)
        try:
            job=await asyncio.to_thread(prepare,await request.json())
            if reservation is None:
                raise ValueError("Native worker reservation unavailable on this ComfyUI installation.")
            ident=uuid.uuid4().hex
            job["cancel"]=threading.Event()
            job["state"]=dict(id=ident,status="queued",mode=job["mode"],name=job["name"],
                total=len(job["rows"]),done=0,changed=0,failed=0,examples=[],selection=job["report"]["selection"],message="Waiting for the current workflow to finish.")
            with guard: active=job
            try:
                reservation.submit(ident,lambda:reserved_work(job),lambda exc:reservation_error(job,exc))
            except Exception:
                finish(job,"error","Could not reserve the GPU worker."); raise
            return web.json_response(snapshot(),status=202)
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)
        except Exception:
            return web.json_response({"error":"Could not queue rewrite. Check ComfyUI console."},status=500)

@routes.post("/pk_calibrator/rewrite/cancel")
async def cancel_route(request):
    with guard:
        job=active
        if not job or job["state"]["status"] in TERMINAL|{"saving"}: return web.json_response(snapshot())
        job["cancel"].set(); update(job,message="Cancellation requested.")
        ident=job["state"]["id"]
    if reservation is not None and reservation.cancel(ident)=="pending":
        finish(job,"cancelled","Cancelled; no set saved.")
    return web.json_response(snapshot())
