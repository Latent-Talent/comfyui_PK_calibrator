"""CPU processing routes; no GPU queue access."""
import asyncio
from aiohttp import web
from .update_gate import guarded
from server import PromptServer
from .processing.pipeline import PRESETS
from .processing.scope import discover,select_scope,scoped_process
from .processing.datasets import load, save

routes = PromptServer.instance.routes
lock = asyncio.Lock()


@routes.get("/pk_calibrator/process/presets")
async def presets(request):
    return web.json_response(PRESETS)


def work(data, commit):
    result, report = scoped_process(data)
    if commit:
        report["report_saved"] = save(data.get("output_name"), result, report, data.get("sets", []))
        report["saved"] = data["output_name"]
    return report


async def handle(request, commit):
    if lock.locked():
        return web.json_response({"error": "Another processing request is active."}, status=409)
    async with lock:
        try:
            data = await request.json()
            report = await asyncio.to_thread(work, data, commit)
            return web.json_response(report)
        except (ValueError, TypeError, UnicodeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except FileExistsError:
            return web.json_response({"error": "Output set already exists. Choose a new name."}, status=409)
        except OSError:
            return web.json_response({"error": "Could not read or save dataset."}, status=400)


@routes.post("/pk_calibrator/process/analyze")
@guarded
async def analyze(request):
    return await handle(request, False)


@routes.post("/pk_calibrator/process/save")
@guarded
async def process_save(request):
    return await handle(request, True)

# Fast count requests do not run near-deduplication or load an LLM.
scope_lock = asyncio.Lock()

def inspect_scope(data):
    rows=load(data)
    selected,stages=select_scope(rows,data,tag_query=data.get("word_query",""))
    if data.get("discover") is True:
        stages["fields"]=discover(rows)
    if data.get("processing_mode")=="gpu":
        stages["eligible_gpu"]=sum(bool(row["prompt"].strip()) for row in selected)
    elif data.get("exact_count") is True:
        result,_=scoped_process(data,rows)
        stages["after_cpu"]=len(result)
    return stages

@routes.post("/pk_calibrator/process/scope")
async def scope(request):
    if scope_lock.locked():
        return web.json_response({"error":"Another selection preview is running."},status=409)
    async with scope_lock:
        try:
            return web.json_response(await asyncio.to_thread(inspect_scope,await request.json()))
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)
