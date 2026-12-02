"""ComfyUI routes. One independent collection job per server."""
import asyncio
import json
import uuid

from aiohttp import web
from server import PromptServer

from .prompt_collector import collect, publish, set_info, set_names, validate_config, library

routes = PromptServer.instance.routes
state = {"status": "idle", "collected": 0, "scanned": 0, "pages": 0, "target": 0}
task = None


@routes.get("/pk_calibrator/set_names")
async def names(request):
    return web.json_response(await asyncio.to_thread(set_names))


@routes.get("/pk_calibrator/sets")
async def sets(request):
    return web.json_response({"sets": await asyncio.to_thread(set_info), "library": await asyncio.to_thread(library().stats)})


@routes.get("/pk_calibrator/collector/status")
async def status(request):
    return web.json_response(dict(state))


async def run_job(config, key):
    try:
        rows = await collect(config, key, state.update)
        publish(config["name"], rows, metadata=config)
        state.update(status="complete", collected=len(rows),
                     message=("Saved." if len(rows) == config["count"] else
                              "Saved fewer prompts than requested; feed exhausted or page limit reached."))
    except asyncio.CancelledError:
        state.update(status="cancelled", message="Cancelled; no set published.")
        raise
    except (RuntimeError, ValueError) as exc:
        state.update(status="error", message=str(exc))
    except Exception:
        # Never expose request headers or API tokens in logs or API responses.
        state.update(status="error", message="Collection failed. Check connectivity, API access and local storage.")


@routes.post("/pk_calibrator/collector/start")
async def start(request):
    global task
    try:
        data = await request.json()
        config, key = await asyncio.to_thread(validate_config, data)
    except ValueError as exc:
        return web.json_response({"error": str(exc) if not isinstance(exc, json.JSONDecodeError)
                                  else "Invalid JSON request."}, status=400)
    except (TypeError, AttributeError):
        return web.json_response({"error": "Invalid collection settings."}, status=400)
    if task is not None and not task.done():
        return web.json_response({"error": "A collection is already running."}, status=409)
    state.clear()
    state.update(id=uuid.uuid4().hex, name=config["name"], status="running",
                 collected=0, scanned=0, pages=0, target=config["count"], message="")
    task = asyncio.create_task(run_job(config, key))
    return web.json_response(dict(state), status=202)


@routes.post("/pk_calibrator/collector/cancel")
async def cancel(request):
    if task is not None and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        if state["status"] == "running":
            state.update(status="cancelled", message="Cancelled; no set published.")
    return web.json_response(dict(state))
