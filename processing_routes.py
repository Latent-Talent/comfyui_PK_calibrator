"""CPU processing routes; no GPU queue access."""
import asyncio
from aiohttp import web
from server import PromptServer
from .processing.pipeline import process, PRESETS
from .processing.datasets import load, save

routes = PromptServer.instance.routes
lock = asyncio.Lock()


@routes.get("/pk_calibrator/process/presets")
async def presets(request):
    return web.json_response(PRESETS)


def work(data, commit):
    rows = load(data)
    result, report = process(rows, data.get("options", {}))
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
async def analyze(request):
    return await handle(request, False)


@routes.post("/pk_calibrator/process/save")
async def process_save(request):
    return await handle(request, True)
