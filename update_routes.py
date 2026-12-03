"""Git update status, explicit installation and user-confirmed restart."""
import asyncio
import time
import logging
import os
import sys
import uuid
from urllib.parse import urlsplit
from aiohttp import web
from server import PromptServer
from . import extension_update as updater, update_gate as gate
from . import collector_routes, rewrite_jobs, calibration_routes, anima_benchmark_routes

routes=PromptServer.instance.routes
lock=asyncio.Lock()
cache=None
checked_at=0.0
boot_id=uuid.uuid4().hex
restart_pending=False
restart_error=None
log=logging.getLogger(__name__)
try:
    running_commit=updater.head()
    running_branch=updater.branch_name()
except updater.UpdateError:
    running_commit=running_branch=None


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
    return (gate.active_requests>0 or anima_benchmark_routes.running() or anima_benchmark_routes.downloading() or (task is not None and not task.done())
            or (rewrite_jobs.reservation is not None and rewrite_jobs.reservation.busy())
            or rewrite_jobs.snapshot()["status"] not in rewrite_jobs.TERMINAL
            or calibration_routes.snapshot()["status"] in calibration_routes.RUNNING)


def view(data):
    idle=not gate.updating and not gate.restart_required and not active_work()
    queue=PromptServer.instance.prompt_queue
    workflow_idle=queue is not None and hasattr(queue,"get_tasks_remaining") and not queue.get_tasks_remaining()
    return dict(data,can_update=data.get("status")=="available" and idle,
                can_switch=bool(data.get("can_switch") and idle and workflow_idle))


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
            cache=await asyncio.to_thread(updater.check,running=running_commit,running_branch=running_branch)
        except updater.UpdateError as exc:
            cache=dict(status="unavailable",message=str(exc))
        checked_at=time.monotonic()
        if cache.get("status")=="restart_required":
            gate.restart_required=True
        return response(view(cache))


async def perform(expected,latest,source,target=None):
    global cache,checked_at
    try:
        async with lock:
            try:
                if target:
                    installed=await asyncio.to_thread(updater.switch_branch,expected,latest,source,target)
                else:
                    installed=await asyncio.to_thread(updater.install,expected,latest,branch=source)
            except updater.UpdateError as exc:
                cache=None
                # A failed/timed-out Git command may still have changed HEAD.
                try:
                    current=await asyncio.to_thread(updater.head)
                    branch=await asyncio.to_thread(updater.branch_name)
                    if (running_commit and current!=running_commit) or (running_branch is not None and branch!=running_branch):
                        gate.restart_required=True
                        cache=dict(status="restart_required",installed=current,running=running_commit,branch=branch,
                                   latest=latest,message="Checkout changed. Restart ComfyUI after verifying the operation manually.")
                except updater.UpdateError:
                    pass
                return response(dict(error=str(exc),restart_required=gate.restart_required),409)
            gate.restart_required=True
            cache=dict(status="restart_required",installed=installed,running=running_commit,branch=target or source,
                       latest=latest,message="Branch switched. Restart ComfyUI." if target else "Update installed. Restart ComfyUI to load the new version.")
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
    task=asyncio.create_task(perform(data["installed"],data["latest"],cache["branch"]))
    return await asyncio.shield(task)


@routes.post("/pk_calibrator/update/switch")
async def switch(request):
    if not valid_request(request):
        return response({"error":"Branch switches require same-origin JSON."},403)
    try:
        data=await request.json()
        if not isinstance(data,dict) or data.get("confirm") is not True:
            return response({"error":"Explicit branch switch confirmation is required."},400)
    except (ValueError,TypeError):
        return response({"error":"Invalid branch switch request."},400)
    if gate.restart_required or gate.updating:
        return response({"error":"Update already running or restart required."},409)
    blocker=restart_blocker()
    if blocker:
        return response({"error":blocker},409)
    target=data.get("target")
    if (not isinstance(target,str) or not cache or not cache.get("can_switch")
        or data.get("installed")!=cache.get("installed") or data.get("source")!=cache.get("branch")
        or target==cache.get("branch") or target not in cache.get("branches",{})
        or data.get("latest")!=cache["branches"][target]):
        return response({"error":"Check the official branches again before switching."},409)
    gate.updating=True
    task=asyncio.create_task(perform(data["installed"],data["latest"],data["source"],target))
    return await asyncio.shield(task)


def restart_blocker():
    if gate.updating or active_work():
        return "Wait for Dataset Manager jobs to finish."
    queue=PromptServer.instance.prompt_queue
    if queue is None or not hasattr(queue,"get_tasks_remaining"):
        return "Cannot verify that the workflow queue is idle. Restart manually."
    if queue.get_tasks_remaining():
        return "Wait for all queued and running workflows to finish before restarting."
    return None


def restart_command():
    argv=getattr(sys,"orig_argv",None)
    if not sys.executable or not argv or len(argv)<2:
        raise RuntimeError("Cannot reconstruct the Python launch command. Restart manually.")
    # Preserve interpreter switches, -m, and all original ComfyUI flags.
    return [sys.executable,*argv[1:]]


def do_restart():
    global restart_pending,restart_error
    try:
        blocker=restart_blocker()
        if blocker:
            raise RuntimeError(blocker)
        command=restart_command()
        log.info("Restarting ComfyUI at the user's request after extension update.")
        for stream in (sys.stdout,sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        # The comfy-cli supervisor provides its own supported reboot protocol.
        session=os.environ.get("__COMFY_CLI_SESSION__")
        if session:
            from pathlib import Path
            Path(session+".reboot").touch()
            os._exit(0)
        os.execv(sys.executable,command)
    except Exception as exc:
        log.exception("Dataset Manager restart failed")
        restart_pending=False
        restart_error="Restart could not proceed. "+(str(exc) if isinstance(exc,RuntimeError) else "Restart ComfyUI manually and check the server console.")


@routes.get("/pk_calibrator/update/restart-status")
async def restart_status(request):
    return response({"boot_id":boot_id,"pending":restart_pending,"error":restart_error})


@routes.post("/pk_calibrator/update/restart")
async def restart(request):
    global restart_pending,restart_error
    if not valid_request(request):
        return response({"error":"Restart requests require same-origin JSON."},403)
    try:
        data=await request.json()
        if not isinstance(data,dict) or data.get("confirm") is not True:
            return response({"error":"Explicit restart confirmation is required."},400)
    except (ValueError,TypeError):
        return response({"error":"Invalid restart request."},400)
    if not gate.restart_required or restart_pending:
        return response({"error":"No pending update restart, or restart is already scheduled."},409)
    blocker=restart_blocker()
    if blocker:
        return response({"error":blocker},409)
    try:
        restart_command()
    except RuntimeError as exc:
        return response({"error":str(exc)},409)
    restart_pending=True
    restart_error=None
    # Give the HTTP response time to leave before replacing the process.
    asyncio.get_running_loop().call_later(0.8,do_restart)
    return response({"boot_id":boot_id,"pending":True},202)
