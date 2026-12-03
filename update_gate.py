"""Event-loop admission gate for new Dataset Manager work during updates."""
from functools import wraps
from aiohttp import web

updating = False
restart_required = False
active_requests = 0


def guarded(handler):
    @wraps(handler)
    async def wrapped(request):
        global active_requests
        if updating or restart_required:
            message = ("Restart ComfyUI to load the installed update." if restart_required
                       else "Dataset Manager update in progress. Try again after it finishes.")
            return web.json_response({"error":message},status=409)
        active_requests += 1
        try:
            return await handler(request)
        finally:
            active_requests -= 1
    return wrapped
