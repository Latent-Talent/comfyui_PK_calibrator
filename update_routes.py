"""Git update status and explicit installation routes; never restart ComfyUI."""
import asyncio
import time
from urllib.parse import urlsplit
from aiohttp import web
from server import PromptServer
from . import extension_update as updater, update_gate as gate
from . import collector_routes, rewrite_jobs, calibration_routes

routes=PromptServer.instance.routes
lock=asyncio.Lock()
cache=None
checked_at=0.0
try:
    running_commit=updater.head()
except updater.UpdateError:
    running_commit=None


def response(data,status=200):
    return web.json_response(data,status=status,headers={"Cache-Control":"no-store"})


def valid_request(request):
    # Prevent simple cross-origin form submissions from invoking Git. This is
    # defense in depth, not authentication; ComfyUI must remain trusted-only.
    if request.content_type!="application/json":
        return False
    if request.headers.get("Sec-Fetch-Site")=="cross-site":
        return False
    origin=request.headers.get("Origin")
    if origin:
        try:
            parsed=urlsplit(origin)
            if parsed.scheme not in ("http","https") or parsed.netloc.lower()!=request.host.lower():
                return False
        except ValueError:
            return False
    return True


def active_work():
    task=collector_routes.task
    return (gate.active_requests>0 or (task is not None and not task.done())
            or (rewrite_jobs.reservation is not None and rewrite_jobs.reservation.busy())
            or rewrite_jobs.snapshot()["status"] not in rewrite_jobs.TERMINAL
            or calibration_routes.snapshot()["status"] in calibration_routes.RUNNING)


def view(data):
    return dict(data,can_update=data.get("status")=="available" and not gate.updating
                and not gate.restart_required and not active_work())


@routes.post("/pk_calibrator/update/check")
async def check(request):
    global cache,checked_at
    if not valid_request(request):
        return response({"error":"Update requests require same-origin JSON."},403)
    try:
        data=await request.json()
        if not isinstance(data,dict):
            return response({"error":"Invalid update check."},400)
    except (ValueError,TypeError):
        return response({"error":"Invalid update check."},400)
    async with lock:
        if gate.restart_required and cache:
            return response(view(cache))
        if not data.get("force") and cache and time.monotonic()-checked_at<300:
            return response(view(cache))
        try:
            cache=await asyncio.to_thread(updater.check,running=running_commit)
        except updater.UpdateError as exc:
            cache=dict(status="unavailable",message=str(exc))
        checked_at=time.monotonic()
        if cache.get("status")=="restart_required":
            gate.restart_required=True
        return response(view(cache))


async def perform(expected,latest):
    global cache,checked_at
    try:
        async with lock:
            try:
                installed=await asyncio.to_thread(updater.install,expected,latest)
            except updater.UpdateError as exc:
                cache=None
                # A failed/timed-out Git command may still have changed HEAD.
                try:
                    current=await asyncio.to_thread(updater.head)
                    if running_commit and current!=running_commit:
                        gate.restart_required=True
                        cache=dict(status="restart_required",installed=current,running=running_commit,
                                   latest=latest,message="Checkout changed. Restart ComfyUI after verifying the update manually.")
                except updater.UpdateError:
                    pass
                return response(dict(error=str(exc),restart_required=gate.restart_required),409)
            gate.restart_required=True
            cache=dict(status="restart_required",installed=installed,running=running_commit,
                       latest=latest,message="Update installed. Restart ComfyUI manually, then refresh the browser.")
            checked_at=time.monotonic()
            return response(view(cache))
    finally:
        gate.updating=False


@routes.post("/pk_calibrator/update/install")
async def install(request):
    if not valid_request(request):
        return response({"error":"Update requests require same-origin JSON."},403)
    try:
        data=await request.json()
        if not isinstance(data,dict) or data.get("confirm") is not True:
            return response({"error":"Explicit update confirmation is required."},400)
    except (ValueError,TypeError):
        return response({"error":"Invalid update request."},400)
    if gate.updating or gate.restart_required:
        return response({"error":"Update already running or restart required."},409)
    if active_work():
        return response({"error":"Wait until active Dataset Manager jobs finish before updating."},409)
    if not cache or cache.get("status")!="available" or data.get("installed")!=cache.get("installed") or data.get("latest")!=cache.get("latest"):
        return response({"error":"Check for updates again before installing."},409)
    # No awaits between admission check and setting the gate. Existing guarded
    # work cannot be in flight, and new work is refused until restart.
    gate.updating=True
    task=asyncio.create_task(perform(data["installed"],data["latest"]))
    return await asyncio.shield(task)
