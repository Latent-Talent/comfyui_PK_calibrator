"""Application-wide dataset rewriting with exclusive native-worker reservation."""
import asyncio
from collections import deque
import math
import threading
import time
import uuid
from aiohttp import web
from .update_gate import guarded
from server import PromptServer
import logging
import torch
import comfy.model_management as mm
import comfy.utils as comfy_utils
from .worker_reservation import WorkerReservation
from .rewrite_store import RewriteStore,RESUMABLE
from .processing.scope import scoped_rewrite
from .processing.rewrite import SYSTEM,user_message,parse_result,derived
from .processing.semantic_pairs import FORMAT, INSTRUCTION
from .processing.prompt_skills import compose, DEFAULT as DEFAULT_SKILL
from .prompt_collector import library

routes=PromptServer.instance.routes
lock=asyncio.Lock()
guard=threading.RLock()
active=None
TERMINAL={"complete","error","cancelled","paused","partial","idle","finalized"}
log=logging.getLogger(__name__)
reservation=None
try:
    # Custom nodes are initialized before the native prompt worker starts.
    reservation=WorkerReservation(PromptServer.instance.prompt_queue,mm.interrupt_current_processing)
except Exception:
    log.exception("Dataset Manager could not reserve the native worker; LLM rewriting is unavailable")

store=None
try:
    store=RewriteStore(library())
    store.recover()
except Exception:
    store=None
    log.exception("Could not recover persisted Dataset Manager rewrite jobs")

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
    cfg={k:raw.get(k,d) for k,d in (("model",""),("clip_type",""),("device","default"),("mtp","auto"),("failure","skip"))}
    if cfg["model"] not in opts["models"] or cfg["clip_type"] not in opts["clip_types"] or cfg["device"] not in opts["devices"]:
        raise ValueError("Choose an installed LLM, compatible CLIP type and device.")
    if cfg["mtp"] not in ("auto","off","2","3","4","5") or cfg["failure"] not in ("abort","keep","skip"):
        raise ValueError("Invalid generation settings.")
    mode_name=raw.get("rewrite_preset","custom")
    if mode_name not in ("custom",FORMAT):
        raise ValueError("Invalid rewrite preset.")
    cfg["rewrite_preset"]=mode_name
    if mode_name==FORMAT:
        instruction,skill=compose(INSTRUCTION,raw.get("anima_skill",DEFAULT_SKILL))
        cfg["semantic_skill"]=skill
    else:
        instruction=raw.get("instruction")
    if not isinstance(instruction,str) or not instruction.strip() or len(instruction)>12000:
        raise ValueError("Enter an edit instruction (up to 12,000 characters).")
    cfg.update(instruction=instruction.strip(),max_tokens=number(raw,"max_tokens",512,32,8192),
               temperature=number(raw,"temperature",0.5,0,2,False),seed=number(raw,"seed",42,0,2147483647),
               preview_count=number(raw,"preview_count",5,1,20),previous_count=number(raw,"previous_count",0,0,20),
               retries=number(raw,"retries",2,0,5))
    mode=data.get("mode"); name=data.get("output_name","")
    if mode not in ("preview","save"): raise ValueError("Invalid rewrite mode.")
    if mode=="save":
        if not isinstance(name,str) or not name.strip(): raise ValueError("Enter a new set name.")
        name=name.strip()
        if library().exists(name): raise ValueError("Output set already exists. Resume its saved rewrite in Process, or choose a new name.")
    rows,report=scoped_rewrite(data)
    if mode_name==FORMAT:
        rows=[row for row in rows if isinstance(row.get("prompt"),str) and 0<len(row["prompt"])<=32000]
        # No history: each teacher must depend only on its own student prompt.
        cfg["previous_count"]=0
    if not rows: raise ValueError("No nonblank prompts match the selection.")
    if mode=="preview": rows=rows[:cfg["preview_count"]]
    return dict(cfg=cfg,rows=[(i,row,0,"pending") for i,row in enumerate(rows)],report=report,mode=mode,name=name,sources=data.get("sets",[]),recent=[],total=len(rows))

def snapshot():
    with guard:
        return dict(active["state"]) if active else {"status":"idle"}

def update(job,**changes):
    with guard: job["state"].update(changes)

def finish(job,status,message,**changes):
    if job["mode"]=="save":
        durable="paused" if status=="cancelled" else status
        try:
            store.transition(job["state"]["id"],durable,message)
            changes.update(store.counts(job["state"]["id"]))
            changes["saved"]=job["name"]
        except Exception:
            log.exception("Could not update durable rewrite status")
            status="error"
            message="Could not update job status; committed prompts remain in SQLite. Restart ComfyUI to recover."
    with guard:
        job["state"].update(status=status,message=message,cancel_requested=False,**changes)
        job["rows"]=None
        job["cfg"]=None


def check_cancel(job):
    if job["cancel"].is_set(): return True
    mm.throw_exception_if_processing_interrupted()
    return False


def generate_one(job,clip,row,index,previous_attempts,recent):
    from comfy_extras.nodes_textgen import TextGenerateV2
    cfg=job["cfg"]; original=row["prompt"]
    error="Invalid output"
    for attempt in range(cfg.get("retries",2)+1):
        if check_cancel(job): return None,attempt,"cancelled",0
        token_budget=min(8192,cfg["max_tokens"]*2**min(previous_attempts+attempt,8))
        seed=(cfg["seed"]+index+1000003*(previous_attempts+attempt))%2**32
        sampling={"sampling_mode":"off"} if cfg["temperature"]==0 else {
            "sampling_mode":"on","temperature":cfg["temperature"],"top_k":40,"top_p":0.95,
            "min_p":0.05,"repetition_penalty":1.05,"presence_penalty":0.0,"seed":seed}
        prompt=user_message(cfg["instruction"],original,recent,cfg["previous_count"])
        if previous_attempts+attempt:
            prompt+="\nReturn a complete valid JSON object containing only the prompt string. Escape quotes and line breaks. Do not add commentary."
            update(job,message=f"Retrying prompt {index+1} · attempt {previous_attempts+attempt+1} · {token_budget} tokens.")
        result=TextGenerateV2.execute(clip=clip,prompt=prompt,max_length=token_budget,sampling_mode=sampling,
            thinking=False,use_default_template=True,mtp=cfg["mtp"],system_prompt=SYSTEM)
        try:
            modified=parse_result(result[0])
            return modified,attempt+1,None,token_budget
        except ValueError as exc:
            error=str(exc)
        if job["cancel"].is_set(): return None,attempt+1,"cancelled",token_budget
    return None,cfg.get("retries",2)+1,error,token_budget


def run_job(job,clip):
    cfg=job["cfg"]; rows=job["rows"]; examples=[]
    recent=deque(job.get("recent",[]),maxlen=cfg["previous_count"])
    persistent=job["mode"]=="save"; ident=job["state"]["id"]
    counts=dict(job.get("counts") or {"done":0,"changed":0,"saved_count":0,"failed":0,"kept":0,"pending":len(rows)})
    started=time.monotonic()
    try:
        if persistent: store.transition(ident,"running","GPU worker reserved.")
        update(job,status="running",message="GPU worker reserved · rewriting prompts.")
        for index,row,previous_attempts,prior_status in rows:
            if check_cancel(job):
                finish(job,"cancelled","Paused; saved prompts are retained." if persistent else "Preview cancelled."); return
            original=row["prompt"]
            modified,attempts,error,budget=generate_one(job,clip,row,index,previous_attempts,recent)
            if error=="cancelled":
                finish(job,"cancelled","Paused; saved prompts are retained." if persistent else "Preview cancelled."); return
            if error is None:
                outcome="success"; out=derived(row,modified,semantic=cfg.get("rewrite_preset")==FORMAT,semantic_skill=cfg.get("semantic_skill"))
                out["rewrite_attempts"]=previous_attempts+attempts
                out["rewrite_max_output_tokens"]=budget
            elif cfg["failure"]=="keep":
                outcome="fallback"; modified=original
                out=derived(row,original); out["rewrite_failed"]=True;out["rewrite_attempts"]=previous_attempts+attempts
            else:
                outcome="failed"; out=None
            if persistent:
                store.record(ident,index,outcome,attempts,out,error)
            # Counts mirror the committed transaction; resume reloads them from SQLite.
            if prior_status=="pending": counts["pending"]-=1
            elif prior_status in ("failed","fallback"):
                counts["failed"]-=1
                if prior_status=="fallback": counts["kept"]-=1;counts["saved_count"]-=1
            if outcome=="success":
                recent.append(modified);counts["done"]+=1;counts["changed"]+=int(modified!=original);counts["saved_count"]+=1
            else:
                counts["failed"]+=1
                if outcome=="fallback" or prior_status=="fallback":
                    counts["kept"]+=1;counts["saved_count"]+=1
            if out is not None and len(examples)<(cfg["preview_count"] if not persistent else 5):
                examples.append({"before":original,"after":modified,"index":index+1})
            update(job,**counts,examples=list(examples),elapsed=round(time.monotonic()-started,1),
                   message=f"Prompt {index+1}: {error}" if error else ("Committed to SQLite." if persistent else "Previewing."))
            if error and cfg["failure"]=="abort":
                finish(job,"paused" if persistent else "error",f"Prompt {index+1}: {error}"+(" · Resume to retry." if persistent else "")); return
            if job["cancel"].is_set():
                finish(job,"cancelled","Paused; saved prompts are retained." if persistent else "Preview cancelled."); return
        with guard:
            if job["cancel"].is_set():
                finish(job,"cancelled","Paused; saved prompts are retained." if persistent else "Preview cancelled."); return
            update(job,status="saving",message="Finalizing job status.")
        if persistent:
            store.transition(ident,"saving","Finalizing job status.")
            if counts["failed"] or counts["pending"]:
                finish(job,"partial","Saved results. Resume to retry failed or remaining prompts.")
            else:
                finish(job,"complete","All prompts saved.")
        else:
            finish(job,"complete","Preview complete; no set saved.")
    except Exception:
        if job["cancel"].is_set():
            finish(job,"cancelled","Paused; saved prompts are retained." if persistent else "Preview cancelled.")
        else:
            finish(job,"error","Native generation or storage failed. Committed prompts are retained; see ComfyUI console." if persistent else "Native generation failed. See ComfyUI console.")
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
            finish(job,"cancelled","Paused; saved prompts are retained." if job["mode"]=="save" else "Preview cancelled."); return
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
               ("Paused; saved prompts are retained." if job["mode"]=="save" else "Preview cancelled.") if job["cancel"].is_set() else
               "Native model loading or generation failed. Committed prompts, if any, are retained. See ComfyUI console.")

@routes.get("/pk_calibrator/rewrite/models")
async def models_route(request): return web.json_response(model_options())

@routes.get("/pk_calibrator/rewrite/status")
async def status_route(request): return web.json_response(snapshot())

def queue_job(job,ident):
    global active
    job["cancel"]=threading.Event()
    counts=job.get("counts") or dict(done=0,changed=0,saved_count=0,failed=0,kept=0,pending=job["total"])
    job["state"]=dict(id=ident,status="queued",mode=job["mode"],name=job["name"],
        total=job["total"],examples=[],selection=job["report"]["selection"],
        message="Waiting for the current workflow to finish.",**counts)
    with guard: active=job
    try:
        reservation.submit(ident,lambda:reserved_work(job),lambda exc:reservation_error(job,exc))
    except Exception:
        finish(job,"error","Could not reserve the GPU worker. Resume to try again.")
        raise
    return snapshot()


@routes.get("/pk_calibrator/rewrite/jobs")
async def list_route(request):
    if store is None: return web.json_response({"error":"Rewrite storage unavailable."},status=503)
    return web.json_response(await asyncio.to_thread(store.list))


@routes.post("/pk_calibrator/rewrite/start")
@guarded
async def start_route(request):
    async with lock:
        if snapshot()["status"] not in TERMINAL:
            return web.json_response({"error":"An LLM rewrite is already active."},status=409)
        try:
            if reservation is None or store is None:
                raise ValueError("Native worker reservation or rewrite storage unavailable.")
            if reservation.busy(): return web.json_response({"error":"The GPU worker is reserved by another Dataset Manager job."},status=409)
            job=await asyncio.to_thread(prepare,await request.json())
            ident=uuid.uuid4().hex
            if job["mode"]=="save":
                await asyncio.to_thread(store.create,ident,job["name"],[row for _,row,_,_ in job["rows"]],
                    job["cfg"],job["report"],job["sources"])
            return web.json_response(queue_job(job,ident),status=202)
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)
        except Exception:
            log.exception("Could not start rewrite")
            return web.json_response({"error":"Could not start rewrite. Check ComfyUI console."},status=500)


@routes.post("/pk_calibrator/rewrite/resume")
@guarded
async def resume_route(request):
    async with lock:
        if snapshot()["status"] not in TERMINAL:
            return web.json_response({"error":"An LLM rewrite is already active."},status=409)
        ident=None;claimed=False
        try:
            if reservation is None or store is None: raise ValueError("Rewrite worker or storage unavailable.")
            if reservation.busy(): return web.json_response({"error":"The GPU worker is reserved by another Dataset Manager job."},status=409)
            data=await request.json();ident=data.get("id")
            if not isinstance(ident,str): raise ValueError("Choose a saved rewrite job.")
            await asyncio.to_thread(store.claim,ident);claimed=True
            job=await asyncio.to_thread(store.plan,ident)
            cfg=job["cfg"];opts=model_options()
            if cfg["model"] not in opts["models"] or cfg["clip_type"] not in opts["clip_types"] or cfg["device"] not in opts["devices"]:
                raise ValueError("Original model or loader is unavailable. Restore it before resuming.")
            job.update(mode="save")
            return web.json_response(queue_job(job,ident),status=202)
        except (ValueError,TypeError,OSError) as exc:
            if claimed: await asyncio.to_thread(store.transition,ident,"paused",str(exc))
            return web.json_response({"error":str(exc)},status=400)
        except Exception:
            log.exception("Could not resume rewrite")
            if claimed: await asyncio.to_thread(store.transition,ident,"error","Could not resume. Check console.")
            return web.json_response({"error":"Could not resume rewrite. Check ComfyUI console."},status=500)


@routes.post("/pk_calibrator/rewrite/finalize")
@guarded
async def finalize_route(request):
    async with lock:
        try:
            if store is None: raise ValueError("Rewrite storage unavailable.")
            data=await request.json()
            if not isinstance(data,dict) or data.get("confirm") is not True: raise ValueError("Confirm finalization.")
            ident=data.get("id")
            if not isinstance(ident,str): raise ValueError("Choose a saved rewrite job.")
            result=await asyncio.to_thread(store.finalize,ident)
            with guard:
                if active and active["state"]["id"]==ident:
                    active["state"].update(status="finalized",message="Partial dataset finalized.",saved=result["name"])
            return web.json_response(result)
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)


@routes.post("/pk_calibrator/rewrite/cancel")
async def cancel_route(request):
    try:
        data=await request.json() if request.can_read_body else {}
        if not isinstance(data,dict): raise ValueError("Invalid cancellation request.")
    except (ValueError,TypeError):
        return web.json_response({"error":"Invalid cancellation request."},status=400)
    with guard:
        job=active
        if not job or job["state"]["status"] in TERMINAL|{"saving"}: return web.json_response(snapshot())
        ident=job["state"]["id"]
        if data.get("id") is not None and data["id"]!=ident:
            return web.json_response({"error":"The active rewrite changed. Refresh its status."},status=409)
        job["cancel"].set(); update(job,message="Pause requested.",cancel_requested=True)
    if reservation is not None and reservation.cancel(ident)=="pending":
        await asyncio.to_thread(finish,job,"cancelled","Paused; saved prompts are retained." if job["mode"]=="save" else "Preview cancelled.")
    return web.json_response(snapshot())
