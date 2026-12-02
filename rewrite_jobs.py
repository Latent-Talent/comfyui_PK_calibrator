"""Application-wide dataset rewriting using the native ComfyUI execution queue."""
import asyncio
from collections import deque
import math
import threading
import time
import uuid
from aiohttp import web
from server import PromptServer
import execution
import comfy.model_management as mm
from comfy_api.latest import io
from .processing.datasets import load,save
from .processing.pipeline import summary
from .processing.scope import scoped_process
from .processing.rewrite import SYSTEM,user_message,parse_result,derived
from .prompt_collector import library

routes=PromptServer.instance.routes
lock=asyncio.Lock()
guard=threading.RLock()
active=None
TERMINAL={"complete","error","cancelled","idle"}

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
        update(job,status="running",message="Rewriting with native ComfyUI generation.")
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

class DatasetRewriteWorker(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="plato_keys.DatasetRewriteWorker",display_name="Dataset Rewrite Worker",
            category="conditioning/plato keys",is_output_node=True,is_dev_only=True,
            inputs=[io.Clip.Input("clip"),io.String.Input("request_id")],outputs=[])
    @classmethod
    def execute(cls,clip,request_id):
        with guard:
            job=active
            if not job or job["state"]["id"]!=request_id or job["state"]["status"]!="queued":
                raise RuntimeError("Dataset rewrite request expired.")
        run_job(job,clip)
        return io.NodeOutput()

async def monitor(job,pid):
    queue=PromptServer.instance.prompt_queue
    missing=0
    while job["state"]["status"] not in TERMINAL:
        await asyncio.sleep(.5)
        if job["state"]["status"] in TERMINAL: return
        history=queue.get_history(prompt_id=pid).get(pid)
        running,pending=queue.get_current_queue_volatile()
        missing=0 if any(item[1]==pid for item in [*running,*pending]) else missing+1
        if history or missing>=4:
            with guard:
                if job["state"]["status"] not in TERMINAL:
                    finish(job,"cancelled" if job["cancel"].is_set() else "error",
                           "Queue item ended before completion; no set saved. Check ComfyUI console.")
            return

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
            ident=uuid.uuid4().hex; pid=str(uuid.uuid4())
            job["cancel"]=threading.Event(); job["prompt_id"]=pid
            job["state"]=dict(id=ident,status="queued",mode=job["mode"],name=job["name"],
                total=len(job["rows"]),done=0,changed=0,failed=0,examples=[],selection=job["report"]["selection"],message="Waiting in ComfyUI queue.")
            cfg=job["cfg"]
            graph={"1":{"class_type":"CLIPLoader","inputs":{"clip_name":cfg["model"],"type":cfg["clip_type"],"device":cfg["device"]}},
                "2":{"class_type":"plato_keys.DatasetRewriteWorker","inputs":{"clip":["1",0],"request_id":ident}}}
            ps=PromptServer.instance
            valid=await execution.validate_prompt(pid,graph,None)
            if not valid[0]: raise ValueError("Native queue validation failed: "+str(valid[1]))
            with guard: active=job
            try:
                num=ps.number; ps.number+=1
                ps.prompt_queue.put((num,pid,graph,{"create_time":int(time.time()*1000),"comfy_usage_source":"plato-dataset-rewrite"},valid[2],{}))
            except Exception:
                finish(job,"error","Queue submission failed."); raise
            asyncio.create_task(monitor(job,pid))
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
        pid=job["prompt_id"]
    queue=PromptServer.instance.prompt_queue
    if queue.delete_queue_item(lambda item:item[1]==pid):
        finish(job,"cancelled","Cancelled; no set saved.")
    else:
        interrupt=getattr(queue,"interrupt_if_running",None)
        if interrupt: interrupt(pid)
    return web.json_response(snapshot())
