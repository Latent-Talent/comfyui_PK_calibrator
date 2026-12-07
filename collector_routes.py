"""ComfyUI routes. One independent collection job per server."""
import asyncio
import json
import uuid
import threading

from aiohttp import web
from .update_gate import guarded
from server import PromptServer

from .prompt_collector import collect, publish, set_info, set_names, validate_config, library, fetch_base_models, HOSTS
from . import hf_collector, civitai_credentials

routes = PromptServer.instance.routes
state = {"status": "idle", "collected": 0, "scanned": 0, "pages": 0, "target": 0}
task = None
hf_cancel = None


@routes.get("/pk_calibrator/set_names")
async def names(request):
    return web.json_response(await asyncio.to_thread(set_names))


@routes.get("/pk_calibrator/sets")
async def sets(request):
    return web.json_response({"sets": await asyncio.to_thread(set_info), "library": await asyncio.to_thread(library().stats)})


@routes.post("/pk_calibrator/sets/delete")
@guarded
async def delete_set(request):
    try:
        data = await request.json()
        if not isinstance(data, dict) or data.get("confirm") is not True:
            raise ValueError("Explicit deletion confirmation is required.")
        name = data.get("name")
        if task is not None and not task.done() and state.get("name") == name:
            return web.json_response({"error": "Wait until this collection finishes or cancel it first."}, status=409)
        result = await asyncio.to_thread(library().delete, name)
        if state.get("name") == name and (task is None or task.done()):
            state.clear()
            state.update(status="idle", collected=0, scanned=0, pages=0, target=0)
        return web.json_response(result)
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except (OSError, TypeError):
        return web.json_response({"error": "Could not delete the saved set."}, status=500)


@routes.get("/pk_calibrator/collector/credential")
async def credential_status(request):
    try:
        return web.json_response(civitai_credentials.status(), headers={"Cache-Control": "no-store"})
    except (OSError, ValueError):
        return web.json_response({"error": "Could not read saved Civitai credential."}, status=500)


@routes.post("/pk_calibrator/collector/credential")
@guarded
async def credential_update(request):
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid credential request.")
        action = data.get("action")
        if action == "save":
            civitai_credentials.save_key(data.get("api_key"))
        elif action == "clear":
            civitai_credentials.clear_key()
        else:
            raise ValueError("Invalid credential action.")
        return web.json_response(civitai_credentials.status(), headers={"Cache-Control": "no-store"})
    except ValueError:
        return web.json_response({"error": "Invalid credential request or API key."}, status=400)
    except OSError:
        return web.json_response({"error": "Could not update saved Civitai credential."}, status=500)


@routes.get("/pk_calibrator/collector/base_models")
async def base_models(request):
    host = request.query.get("host", "civitai.red")
    if host not in HOSTS:
        return web.json_response({"error": "Unsupported Civitai source."}, status=400)
    try:
        return web.json_response({"models": await fetch_base_models(host)})
    except Exception:
        return web.json_response({"error": "Civitai base-model list unavailable; enter the model manually."}, status=502)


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
@guarded
async def start(request):
    global task, hf_cancel
    try:
        data = await request.json()
        config, key = await asyncio.to_thread(validate_config, data)
    except ValueError as exc:
        return web.json_response({"error": str(exc) if not isinstance(exc, json.JSONDecodeError)
                                  else "Invalid JSON request."}, status=400)
    except (TypeError, AttributeError):
        return web.json_response({"error": "Invalid collection settings."}, status=400)
    except OSError:
        return web.json_response({"error": "Could not read saved Civitai credential or library."}, status=500)
    if task is not None and not task.done():
        return web.json_response({"error": "A collection is already running."}, status=409)
    if data.get("api_key", "").strip():
        try:
            civitai_credentials.save_key(key)
        except OSError:
            return web.json_response({"error": "Could not save Civitai credential."}, status=500)
    state.clear()
    hf_cancel = None
    state.update(id=uuid.uuid4().hex, name=config["name"], provider="civitai", status="running",
                 collected=0, scanned=0, pages=0, target=config["count"],
                 search_term=config["search_term"], message="")
    task = asyncio.create_task(run_job(config, key))
    return web.json_response(dict(state), status=202)


@routes.get("/pk_calibrator/collector/hf_sources")
async def hf_sources(request):
    return web.json_response(hf_collector.SOURCES)


async def run_hf_job(config, cancelled):
    loop = asyncio.get_running_loop()
    job_id = state["id"]

    def update(**changes):
        def apply():
            if state.get("id") == job_id and state["status"] == "running" and not cancelled.is_set():
                state.update(changes)
        loop.call_soon_threadsafe(apply)

    try:
        rows, next_offset = await asyncio.to_thread(hf_collector.collect, config, cancelled, update)
        if cancelled.is_set():
            state.update(status="cancelled", message="Cancelled; no set published.")
            return
        if not rows:
            raise RuntimeError("No matching prompts at this offset. Check the dataset or length filters.")
        # Publish synchronously once streaming is finished so cancellation cannot race the transaction.
        publish(config["name"], rows, metadata=dict(config, next_offset=next_offset))
        state.update(status="complete", collected=len(rows), next_offset=next_offset,
                     message="Saved." if len(rows) == config["count"] else
                     "Saved fewer prompts than requested; stream exhausted or scan limit reached.")
    except (ValueError, RuntimeError) as exc:
        state.update(status="cancelled" if cancelled.is_set() else "error",
                     message="Cancelled; no set published." if cancelled.is_set() else str(exc))
    except Exception:
        state.update(status="cancelled" if cancelled.is_set() else "error",
                     message="Cancelled; no set published." if cancelled.is_set() else
                     "Hugging Face import failed. Check connectivity, dataset availability and local storage.")


@routes.post("/pk_calibrator/collector/hf_start")
@guarded
async def hf_start(request):
    global task, hf_cancel
    if task is not None and not task.done():
        return web.json_response({"error": "A collection is already running."}, status=409)
    try:
        data = await request.json()
        config = await asyncio.to_thread(hf_collector.validate, data, library())
    except (ValueError, TypeError, OSError) as exc:
        return web.json_response({"error": str(exc)}, status=400)
    if task is not None and not task.done():
        return web.json_response({"error": "A collection is already running."}, status=409)
    hf_cancel = threading.Event()
    state.clear()
    state.update(id=uuid.uuid4().hex, name=config["name"], provider="huggingface",
                 status="running", collected=0, scanned=0, pages=0,
                 target=config["count"], dataset=config["dataset"], seed=config["seed"], next_offset=config["offset"], message="Connecting to Hugging Face…")
    task = asyncio.create_task(run_hf_job(config, hf_cancel))
    return web.json_response(dict(state), status=202)


@routes.post("/pk_calibrator/collector/cancel")
async def cancel(request):
    if task is not None and not task.done():
        if hf_cancel is not None:
            hf_cancel.set()
            state.update(message="Cancelling after the current stream read…")
            return web.json_response(dict(state))
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        if state["status"] == "running":
            state.update(status="cancelled", message="Cancelled; no set published.")
    return web.json_response(dict(state))


@routes.post("/pk_calibrator/prompt_set/preview")
async def prompt_set_preview(request):
    """Resolve the workflow node's current selection without modifying the library."""
    from .prompt_cycle import load_prompt, preview_token
    from . import civitai_preview
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid prompt preview request.")
        name = data.get("prompt_set")
        position, start, end, seed, stride = (data.get(k) for k in ("position", "start", "end", "seed", "stride"))
        if not isinstance(name, str) or any(type(v) is not int for v in (position, start, end, seed, stride)):
            raise ValueError("Invalid prompt selection.")
        if not (0 <= position <= 2147483647 and 1 <= start <= 50000 and 0 <= end <= 50000
                and 0 <= seed <= 2147483647 and 1 <= stride <= 50000):
            raise ValueError("Prompt selection is out of range.")
        order, boundary = data.get("order"), data.get("boundary")
        args = (position, order, start, end, seed, boundary, stride)
        result, metadata = await asyncio.to_thread(load_prompt, library(), name, *args, include_metadata=True)
        image_id = civitai_preview.image_id(metadata.get("image_id")) if civitai_preview.is_reference(metadata) else None
        return web.json_response(dict(prompt=result[0], index=result[1], total=result[2],
                                      range_count=result[3], token=preview_token(result, *args),
                                      civitai_image_id=image_id, ordinal=metadata["ordinal"],
                                      membership_token=metadata["membership_token"]),
                                 headers={"Cache-Control": "no-store"})
    except (ValueError, TypeError, OSError) as exc:
        return web.json_response({"error": str(exc)}, status=400, headers={"Cache-Control": "no-store"})
