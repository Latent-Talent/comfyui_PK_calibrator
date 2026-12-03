"""Queue fixed Anima benchmark graphs through the native single prompt worker."""
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import time
import uuid
from aiohttp import web
import execution
import folder_paths
import nodes
from server import PromptServer
from .prompt_collector import library
from .processing.anima_benchmark import graph,select_pairs,RUN_ID,NEGATIVE
from .pk_calibration.format import discover_keys,load_key
from .update_gate import guarded
from . import anima_model_download as assets
from threading import Event, Lock

log=logging.getLogger(__name__)
routes=PromptServer.instance.routes
lock=asyncio.Lock()
active=None
task=None
ACTIVE=("queued","running","stopping")
download_state={"status":"idle"}
download_task=None
download_cancel=Event()
download_guard=Lock()


def downloading():
    return download_task is not None and not download_task.done()


def download_update(**kw):
    with download_guard:download_state.update(kw)


def download_snapshot():
    with download_guard:return dict(download_state)


def running():
    return active is not None and active["status"] in ACTIVE


def root():
    path=library().root/".anima_benchmarks"
    path.mkdir(parents=True,exist_ok=True)
    return path


def persist(state):
    path=root()/(state["id"]+".json")
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(state,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def saved(ident):
    if not isinstance(ident,str) or not RUN_ID.fullmatch(ident):raise ValueError("Invalid benchmark ID.")
    if active and ident==active["id"]:return active
    path=root()/(ident+".json")
    if not path.is_file():raise ValueError("Benchmark not found.")
    state=json.loads(path.read_text(encoding="utf-8"))
    if state["status"] in ACTIVE:
        state.update(status="interrupted",message="Server restarted; completed comparisons retained.")
    return state


def choices():
    schema=nodes.CLIPLoader.INPUT_TYPES()
    sampler=nodes.KSampler.INPUT_TYPES()["required"]
    sets=[]
    lib=library()
    for item in lib.info():
        if item.get("incomplete"):continue
        info=lib.describe(item["name"])
        if info["kind"]=="prepared" and info["metadata"].get("semantic_pairs"):
            sets.append(dict(name=item["name"],count=item["count"],validation=info["metadata"].get("validation",0)))
    return dict(datasets=sets,models=folder_paths.get_filename_list("diffusion_models"),
                clips=folder_paths.get_filename_list("text_encoders"),
                vaes=list(nodes.VAELoader.INPUT_TYPES()["required"]["vae_name"][0]),
                loras=folder_paths.get_filename_list("loras"),keys=sorted(discover_keys()),
                clip_types=list(schema["required"]["type"][0]),
                samplers=list(sampler["sampler_name"][0]),schedulers=list(sampler["scheduler"][0]),
                negative=NEGATIVE,official=assets.installed())


def config(data):
    if not isinstance(data,dict):raise ValueError("Invalid benchmark settings.")
    opts=choices()
    cfg={}
    for name,options in (("dataset",[x["name"] for x in opts["datasets"]]),("model",opts["models"]),
                         ("clip",opts["clips"]),("vae",opts["vaes"]),("sampler",opts["samplers"]),
                         ("scheduler",opts["schedulers"])):
        value=data.get(name)
        if not isinstance(value,str) or value not in options:raise ValueError("Select a valid "+name+".")
        cfg[name]=value
    for name,default,lo,hi in (("width",768,256,2048),("height",768,256,2048),("steps",30,1,150),
                                ("limit",5,1,100),("sample_seed",42,0,2147483647),
                                ("seed",42,0,9007199254740991),("seed_count",1,1,5)):
        value=data.get(name,default)
        if type(value) is not int or not lo<=value<=hi:raise ValueError("Invalid "+name+".")
        cfg[name]=value
    if cfg["width"]%16 or cfg["height"]%16:raise ValueError("Dimensions must be multiples of 16.")
    if cfg["seed"]+cfg["seed_count"]-1>9007199254740991:raise ValueError("Seed range exceeds browser-safe integer limit.")
    if cfg["limit"]*cfg["seed_count"]>100:raise ValueError("At most 100 pair/seed comparisons per run.")
    for name,default,lo,hi in (("cfg",4.,0.,20.),("lora_strength",1.,-2.,2.)):
        value=data.get(name,default)
        if type(value) not in (float,int) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError("Invalid "+name+".")
        cfg[name]=value
    cfg["negative"]=data.get("negative",NEGATIVE)
    if not isinstance(cfg["negative"],str) or len(cfg["negative"])>32000:raise ValueError("Invalid negative prompt.")
    cfg["split"]=data.get("split","validation")
    if cfg["split"] not in ("train","validation"):raise ValueError("Invalid split.")
    for name,options in (("lora",opts["loras"]),("key",opts["keys"]),("source",opts["clips"])):
        value=data.get(name,"")
        if not isinstance(value,str) or (value and value not in options):raise ValueError("Invalid "+name+".")
        cfg[name]=value
    cfg["source_type"]=data.get("source_type","qwen_image")
    if cfg["source_type"] not in opts["clip_types"]:raise ValueError("Invalid source CLIP type.")
    if bool(cfg["key"])!=bool(cfg["source"]):raise ValueError("Select both source encoder and baseline key, or neither.")
    if cfg["key"]:
        key=load_key(discover_keys()[cfg["key"]])
        if key.meta.target_preset!="anima":raise ValueError("Choose an Anima Plato Key.")
    pairs=select_pairs(library().rows(cfg["dataset"]),cfg["split"],cfg["limit"],cfg["sample_seed"])
    return cfg,pairs


def image_refs(history,outputs,ident):
    result={}
    for variant,node_id in outputs.items():
        images=history.get("outputs",{}).get(node_id,{}).get("images",[])
        if len(images)!=1:continue
        ref=images[0]
        name=ref.get("filename","")
        folder=ref.get("subfolder","").replace("\\","/")
        if ref.get("type")=="output" and folder==f"pk_anima_benchmark/{ident}" and isinstance(name,str) and name.endswith(".png") and "/" not in name and "\\" not in name:
            result[variant]=dict(filename=name,subfolder=folder,type="output")
    return result


async def enqueue(state,workflow,outputs,pid):
    server=PromptServer.instance
    if hasattr(server,"node_replace_manager"):server.node_replace_manager.apply_replacements(workflow)
    valid=await execution.validate_prompt(pid,workflow,None)
    if not valid[0] or not set(outputs.values()).issubset(valid[2]):
        raise ValueError("Benchmark workflow validation failed: "+str(valid[1] or valid[3])[:1500])
    if state["cancel"]:return False
    number=server.number
    server.number+=1
    server.prompt_queue.put((number,pid,workflow,{"create_time":int(time.time()*1000)},valid[2],{}))
    return True


async def await_result(state,pid):
    q=PromptServer.instance.prompt_queue
    while True:
        # Atomic history/queue check avoids treating the transition to done as
        # disappearance. Never send a global interrupt or clear unrelated work.
        with q.mutex:
            history=q.get_history(prompt_id=pid).get(pid)
            pending=any(x[1]==pid for x in q.queue)
            executing=any(x[1]==pid for x in q.currently_running.values())
            if state["cancel"] and pending:
                q.delete_queue_item(lambda x:x[1]==pid)
                pending=False
        if history is not None:return history
        if not pending and not executing:return None
        state["status"]="stopping" if state["cancel"] else "running" if executing else "queued"
        state["message"]="Finishing current comparison…" if state["cancel"] else "Generating comparison…" if executing else "Waiting in ComfyUI queue…"
        await asyncio.sleep(.5)


async def run(state,pairs):
    cfg=state["config"]
    try:
        for pair in pairs:
            for offset in range(cfg["seed_count"]):
                if state["cancel"]:break
                seed=cfg["seed"]+offset
                index=len(state["results"])+1
                workflow,outputs=graph(cfg,pair,seed,state["id"],index)
                pid=str(uuid.uuid4())
                state.update(prompt_id=pid,status="queued",message=f"Queueing comparison {index}/{state['total']}")
                if not await enqueue(state,workflow,outputs,pid):break
                history=await await_result(state,pid)
                if history is None:
                    if state["cancel"]:break
                    raise RuntimeError("Comparison removed from native queue or history cleared.")
                refs=image_refs(history,outputs,state["id"])
                complete=(history.get("status") or {}).get("completed") is True and len(refs)==len(outputs)
                record=dict(index=index,pair_id=pair["original_sha256"],original=pair["original"],enhanced=pair["enhanced"],
                            seed=seed,prompt_id=pid,images=refs,status="complete" if complete else "error",scores={},
                            semantic_skill=pair.get("skill"))
                if not complete:
                    record["error"]="Native workflow did not complete all variants. See ComfyUI history/console."
                state["results"].append(record)
                state["done"]=len(state["results"])
                persist(state)
                if not complete:raise RuntimeError(record["error"])
            if state["cancel"]:break
        state.update(status="cancelled" if state["cancel"] else "complete",message="Stopped; completed results retained." if state["cancel"] else "Benchmark complete.")
    except Exception as exc:
        log.exception("Anima benchmark failed")
        state.update(status="error",message=str(exc)[:1500])
    finally:
        state["prompt_id"]=None
        try:persist(state)
        except OSError:log.exception("Could not save benchmark results")
    if state["status"]=="complete" and cfg.get("auto_evaluation"):
        try:
            from .anima_evaluation_routes import submit
            submit(state,cfg["auto_evaluation"])
        except Exception as exc:
            state["message"]="Generation complete; automatic evaluation could not start: "+str(exc)[:500]
            persist(state)


@routes.get("/pk_calibrator/anima-benchmark/options")
async def options(request):
    try:return web.json_response(await asyncio.to_thread(choices))
    except Exception:
        log.exception("Could not list Anima benchmark options")
        return web.json_response({"error":"Could not list benchmark options."},status=500)


@routes.get("/pk_calibrator/anima-benchmark/runs")
async def runs(request):
    records=[]
    for path in sorted(root().glob("*.json"),key=lambda p:p.stat().st_mtime,reverse=True)[:100]:
        try:
            s=saved(path.stem)
            records.append({k:s[k] for k in ("id","status","created","done","total")}|{"dataset":s["config"]["dataset"]})
        except (OSError,ValueError,KeyError,TypeError):continue
    return web.json_response(dict(runs=records,active=active["id"] if running() else None))


@routes.get("/pk_calibrator/anima-benchmark/status")
async def status(request):
    return web.json_response(active or {"status":"idle"})


@routes.post("/pk_calibrator/anima-benchmark/load")
async def load(request):
    try:return web.json_response(saved((await request.json()).get("id")))
    except (ValueError,TypeError,AttributeError,OSError) as exc:return web.json_response({"error":str(exc)},status=400)


@routes.post("/pk_calibrator/anima-benchmark/start")
@guarded
async def start(request):
    global active,task
    async with lock:
        if running() or downloading():return web.json_response({"error":"A benchmark or model download is already running."},status=409)
        try:
            from .rewrite_jobs import reservation
            if reservation is not None and reservation.busy():raise ValueError("Another Dataset Manager GPU job is active.")
            raw=await request.json()
            cfg,pairs=await asyncio.to_thread(config,raw)
            if raw.get("auto_evaluate") is True:
                from .anima_evaluation_routes import validate_config
                cfg["auto_evaluation"]=await asyncio.to_thread(validate_config,raw.get("evaluation"))
            if reservation is not None and reservation.busy():raise ValueError("Another Dataset Manager GPU job is active.")
            state=dict(id=uuid.uuid4().hex,created=time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime()),config=cfg,
                       status="queued",message="Starting benchmark…",done=0,total=len(pairs)*cfg["seed_count"],
                       results=[],prompt_id=None,cancel=False)
            persist(state)
            active=state
            task=asyncio.create_task(run(state,pairs))
            return web.json_response(state,status=202)
        except (ValueError,TypeError,OSError,RuntimeError) as exc:return web.json_response({"error":str(exc)},status=400)


@routes.post("/pk_calibrator/anima-benchmark/stop")
async def stop(request):
    try:
        data=await request.json()
        if not isinstance(data,dict) or not running() or data.get("id")!=active["id"]:raise ValueError("No matching active benchmark.")
        active.update(cancel=True,status="stopping",message="Stopping after the current comparison (queued comparison will be removed).")
        return web.json_response(active)
    except (ValueError,TypeError) as exc:return web.json_response({"error":str(exc)},status=400)


@routes.post("/pk_calibrator/anima-benchmark/score")
@guarded
async def score(request):
    try:
        d=await request.json()
        if not isinstance(d,dict):raise ValueError("Invalid score.")
        state=saved(d.get("id"))
        index=d.get("index")
        if type(index) is not int or not 1<=index<=len(state["results"]):raise ValueError("Invalid comparison.")
        row=state["results"][index-1]
        variant=d.get("variant")
        if not isinstance(variant,str) or variant not in row["images"]:raise ValueError("Invalid variant.")
        adherence,quality=d.get("adherence"),d.get("quality")
        if any(type(x) is not int or not 0<=x<=5 for x in (adherence,quality)):raise ValueError("Scores must be 0–5 (0 = unrated).")
        row["scores"][variant]=dict(adherence=adherence,quality=quality)
        persist(state)
        return web.json_response(state)
    except (ValueError,TypeError,OSError) as exc:return web.json_response({"error":str(exc)},status=400)


def download_work():
    try:
        selected=assets.installed()
        for role,(_,name,_,_) in assets.ASSETS.items():
            if download_cancel.is_set():raise InterruptedError()
            if role in selected:continue
            download_update(status="running",file=name,received=0,total_bytes=0,installed=dict(selected))
            selected[role]=assets.download_one(role,lambda r,n,t:download_update(received=n,total_bytes=t),download_cancel.is_set)
        download_update(status="complete",message="Official Anima files ready.",installed=dict(selected))
    except InterruptedError:
        download_update(status="cancelled",message="Download cancelled. Completed files retained.")
    except Exception as exc:
        log.exception("Official Anima download failed")
        download_update(status="error",message="Download failed. Check free space, network and console. "+(str(exc) if isinstance(exc,RuntimeError) else "")[:500])


@routes.get("/pk_calibrator/anima-benchmark/download/status")
async def download_status(request):
    return web.json_response(download_snapshot())


@routes.post("/pk_calibrator/anima-benchmark/download")
@guarded
async def start_download(request):
    global download_task
    from .update_routes import valid_request
    if not valid_request(request):return web.json_response({"error":"Same-origin JSON required."},status=403)
    try:
        d=await request.json()
        if not isinstance(d,dict) or d.get("confirm") is not True:raise ValueError("Confirm official model download.")
        async with lock:
            if downloading() or running():raise ValueError("A benchmark or download is already active.")
            download_cancel.clear()
            with download_guard:
                download_state.clear()
                download_state.update(status="running",message="Checking existing files…",installed={},received=0,total_bytes=0)
            download_task=asyncio.create_task(asyncio.to_thread(download_work))
            return web.json_response(download_snapshot(),status=202)
    except (ValueError,TypeError) as exc:return web.json_response({"error":str(exc)},status=400)


@routes.post("/pk_calibrator/anima-benchmark/download/cancel")
async def cancel_download(request):
    from .update_routes import valid_request
    if not valid_request(request):return web.json_response({"error":"Same-origin JSON required."},status=403)
    if downloading():download_cancel.set();download_update(message="Cancelling download…")
    return web.json_response(download_snapshot())
