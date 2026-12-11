"""On-demand lookup of an original image referenced by a saved prompt.

No image files are downloaded by the collector or stored in the library.
The server resolves the authenticated API lookup; the browser displays the
validated CDN URL without receiving the API key. Optional workflow checks
read original image metadata in memory without storing the image.
"""
import asyncio
import json
from urllib.parse import urlsplit, urlunsplit

from .image_workflow import MAX_IMAGE_BYTES, workflow_from_bytes

import aiohttp

HOSTS = {"civitai.com", "civitai.red"}
CDNS = {"image.civitai.com", "imagecache.civitai.com",
        "image.civitai.red", "imagecache.civitai.red"}
MAX_ID = 9007199254740991  # JS safe integer


def image_id(value):
    if type(value) is str and value.isascii() and value.isdigit() and len(value) <= 16:
        value = int(value)
    if type(value) is int and 0 < value <= MAX_ID:
        return value
    return None


def valid_host(value):
    return isinstance(value, str) and value in HOSTS


def is_reference(row):
    return image_id(row.get("image_id")) is not None and (
        row.get("source") == "civitai" or row.get("rewrite_original_source") == "civitai"
        or valid_host(row.get("civitai_host")))


def rating_mask(value):
    return value if type(value) is int and 1 <= value <= 31 else 0


def reference(lib, dataset, ident):
    """Only resolve a reference actually stored in the requested dataset."""
    ident = image_id(ident)
    if ident is None:
        raise ValueError("Invalid Civitai image ID.")
    if not isinstance(dataset, str):
        raise ValueError("Select a saved dataset.")
    with lib.review_snapshot([dataset]) as (db, _):
        for item in db.execute("""SELECT m.metadata AS row_meta, d.metadata AS set_meta
            FROM memberships m JOIN datasets d ON d.id=m.dataset_id
            WHERE d.name=? AND CAST(json_extract(m.metadata,'$.image_id') AS INTEGER)=?""",
            (dataset, ident)):
            row = json.loads(item["row_meta"])
            if not is_reference(row) or image_id(row.get("image_id")) != ident:
                continue
            meta = json.loads(item["set_meta"])
            host = row.get("civitai_host")
            if not valid_host(host):
                host = meta.get("host") if isinstance(meta, dict) else None
            if not valid_host(host):
                host = "civitai.com"  # legacy derived sets may lack host provenance
            # Never broaden the rating scope beyond the saved reference.
            mask = rating_mask(row.get("rewrite_original_rating_bits")) or rating_mask(row.get("rating_bits")) or 1
            return ident, host, mask
    raise ValueError("This dataset has no matching Civitai image reference.")


def valid_url(value):
    if not isinstance(value, str) or len(value) > 8192 or "\\" in value:
        return False
    if any(ord(c) <= 32 or ord(c) == 127 for c in value):
        return False
    try:
        parts = urlsplit(value)
        return (parts.scheme == "https" and parts.hostname in CDNS
                and parts.username is None and parts.password is None
                and parts.port in (None, 443) and bool(parts.path) and not parts.fragment)
    except ValueError:
        return False


def result(data, ident, host, mask, rating_bits):
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise RuntimeError("Unexpected Civitai image response.")
    for item in data["items"]:
        if not isinstance(item, dict) or image_id(item.get("id")) != ident:
            continue
        if item.get("type", "image") != "image":
            continue
        level = rating_bits(item)
        if not level or level & mask != level:
            continue
        url = item.get("url")
        if not valid_url(url):
            raise RuntimeError("Civitai returned an unsupported image URL.")
        return {"url": url, "image_id": ident, "page_url": f"https://{host}/images/{ident}"}
    raise RuntimeError("Image unavailable. It may have been removed, restricted, or reclassified since collection.")


async def lookup(ident, host, mask, key, rating_bits):
    if not valid_host(host) or image_id(ident) is None or not rating_mask(mask):
        raise ValueError("Invalid Civitai image reference.")
    params = {"imageId": str(ident), "limit": "1", "type": "image",
              "browsingLevel": str(mask)}
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    # No credential forwarding on redirects or to the image CDN.
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20), headers=headers) as session:
        try:
            async with session.get("https://" + host + "/api/v1/images", params=params,
                                   allow_redirects=False) as response:
                if response.status == 429:
                    raise RuntimeError("Civitai rate limit reached. Try again shortly.")
                if response.status in (401, 403):
                    raise RuntimeError("Civitai denied access. Check the saved API key and account permissions.")
                if response.status == 404:
                    raise RuntimeError("Image no longer available on Civitai.")
                if response.status != 200:
                    raise RuntimeError(f"Civitai image lookup returned HTTP {response.status}.")
                return result(await response.json(), ident, host, mask, rating_bits)
        except (aiohttp.ClientError, asyncio.TimeoutError):
            raise RuntimeError("Could not contact Civitai. Try again later.") from None


def original_url(url):
    """Request the original rather than a transformed CDN thumbnail."""
    if not valid_url(url):
        raise ValueError("Invalid Civitai image URL.")
    parts = urlsplit(url)
    if parts.query:
        return url
    segments = parts.path.split("/")
    if len(segments) >= 4 and segments[1] and segments[2]:
        if "=" in segments[3]:
            segments[3] = "original=true"
        elif len(segments) == 4 and segments[3]:
            segments.insert(3, "original=true")
        else:
            return url
        candidate = urlunsplit(parts._replace(path="/".join(segments)))
        if valid_url(candidate):
            return candidate
    return url


async def check_workflow(url):
    """Read only an authorized CDN URL; never forward Civitai API credentials."""
    if not valid_url(url):
        return {"workflow_status": "unavailable"}
    original = original_url(url)
    urls = (original,) if original == url else (original, url)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12),
                                         headers={"Accept": "image/*"}) as session:
            for candidate in urls:
                async with session.get(candidate, allow_redirects=False) as response:
                    if response.status != 200:
                        continue
                    if response.content_length is not None and response.content_length > MAX_IMAGE_BYTES:
                        return {"workflow_status": "unavailable"}
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(64 * 1024):
                        if len(data) + len(chunk) > MAX_IMAGE_BYTES:
                            return {"workflow_status": "unavailable"}
                        data.extend(chunk)
                    workflow = await asyncio.to_thread(workflow_from_bytes, bytes(data))
                    if workflow is not None:
                        return {"workflow_status": "available", "workflow": workflow}
                    if candidate == url:
                        return {"workflow_status": "none"}
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError):
        pass
    return {"workflow_status": "unavailable"}
