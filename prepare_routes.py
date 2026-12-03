"""Application-wide deterministic dataset preparation."""
import asyncio
from aiohttp import web
from .update_gate import guarded
from server import PromptServer
from .prompt_collector import library
from .processing.prepare import prepare, PRESETS, inspect_words

routes=PromptServer.instance.routes
lock=asyncio.Lock()

def work(data,save):
    lib=library()
    rows,report=prepare(lib,data)
    if save:
        if not report["ready"]:
            raise ValueError("Requested composition cannot be satisfied. Preview and adjust source allocations, filters or total.")
        name=data.get("name")
        lib.publish(name,rows,kind="prepared",metadata=report)
        report["saved"]=name
    return report

async def handle(request,save):
    if lock.locked():
        return web.json_response({"error":"Another preparation request is running."},status=409)
    async with lock:
        try:
            data=await request.json()
            return web.json_response(await asyncio.to_thread(work,data,save))
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)

@routes.get("/pk_calibrator/prepare/presets")
async def presets(request):
    return web.json_response(PRESETS)

@routes.post("/pk_calibrator/prepare/preview")
@guarded
async def preview(request):
    return await handle(request,False)

@routes.post("/pk_calibrator/prepare/save")
@guarded
async def save(request):
    return await handle(request,True)


# Vocabulary scans do not hold the preparation/save lock or load models.
word_lock=asyncio.Lock()

@routes.post("/pk_calibrator/prepare/words")
async def words(request):
    async with word_lock:
        try:
            data=await request.json()
            return web.json_response(await asyncio.to_thread(inspect_words,library(),data))
        except (ValueError,TypeError,OSError) as exc:
            return web.json_response({"error":str(exc)},status=400)
