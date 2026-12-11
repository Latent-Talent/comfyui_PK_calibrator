"""Bounded, in-memory detection of editable workflows in original images."""
import io
import json
import zlib

from PIL import Image

MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_WORKFLOW_BYTES = 4 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _inflate(data):
    reader = zlib.decompressobj()
    raw = reader.decompress(data, MAX_WORKFLOW_BYTES + 1)
    return raw if len(raw) <= MAX_WORKFLOW_BYTES and reader.eof else None


def _png_workflows(data):
    offset = 8
    while offset + 12 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        kind = data[offset + 4:offset + 8]
        end = offset + 12 + size
        if end > len(data) or kind == b"IEND":
            return
        if kind in (b"tEXt", b"zTXt", b"iTXt"):
            chunk = data[offset + 8:offset + 8 + size]
            name, sep, value = chunk.partition(b"\0")
            if sep and name == b"workflow":
                if kind == b"tEXt":
                    yield value, "latin-1"
                elif kind == b"zTXt" and value[:1] == b"\0":
                    raw = _inflate(value[1:])
                    if raw is not None:
                        yield raw, "latin-1"
                elif kind == b"iTXt" and len(value) >= 2 and value[1] == 0:
                    flag = value[0]
                    _, sep1, remaining = value[2:].partition(b"\0")
                    _, sep2, payload = remaining.partition(b"\0")
                    if sep1 and sep2 and flag in (0, 1):
                        raw = _inflate(payload) if flag else payload
                        if raw is not None:
                            yield raw, "utf-8"
        offset = end


def _graph_json(value):
    if not isinstance(value, str) or len(value.encode("utf-8")) > MAX_WORKFLOW_BYTES:
        return None
    try:
        graph = json.loads(value)
    except (ValueError, RecursionError):
        return None
    if not isinstance(graph, dict) or not isinstance(graph.get("nodes"), list):
        return None
    if not isinstance(graph.get("links"), list):
        return None
    if not all(isinstance(node, dict) and isinstance(node.get("type"), str)
               for node in graph["nodes"]):
        return None
    # Reject JSON constants that the browser's native JSON importer cannot read.
    try:
        json.dumps(graph, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        return value
    except (ValueError, RecursionError):
        return None


def workflow_from_metadata(value, depth=0):
    """Civitai exposes the graph in meta.comfy; accept only actual UI graphs."""
    if depth > 4:
        return None
    if isinstance(value, bytes):
        if len(value) > MAX_WORKFLOW_BYTES:
            return None
        if value.startswith(b"UNICODE\0"):
            raw = value[8:]
            encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-16-le" if raw[1:2] == b"\0" else "utf-16-be")
            value = raw.decode(encoding, errors="replace")
        elif value.startswith(b"ASCII\0\0\0"):
            value = value[8:].decode("utf-8", errors="replace")
        else:
            value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        if len(value) > MAX_WORKFLOW_BYTES:
            return None
        value = value.strip("\0 \r\n\t")
        if value.startswith("workflow:"):
            value = value[len("workflow:"):]
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("nodes"), list):
        try:
            raw = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        except (ValueError, TypeError, RecursionError):
            return None
        return _graph_json(raw)
    for key in ("workflow", "comfy"):
        if key in value:
            graph = workflow_from_metadata(value[key], depth + 1)
            if graph:
                return graph
    return None


def workflow_from_bytes(data):
    """Return an embedded graph, never an API prompt or A1111 parameters."""
    if len(data) > MAX_IMAGE_BYTES:
        return None
    try:
        if data.startswith(PNG_SIGNATURE):
            for raw, encoding in _png_workflows(data):
                if len(raw) <= MAX_WORKFLOW_BYTES:
                    graph = _graph_json(raw.decode(encoding))
                    if graph is not None:
                        return graph
            return None
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("WEBP", "JPEG"):
                return None
            exif = image.getexif()
            # WebP uses prefixed text; legacy JPEG may use nested EXIF UserComment.
            values = list(exif.values()) + list(exif.get_ifd(34665).values())
            for value in values:
                if isinstance(value, str) and value.startswith("workflow:"):
                    graph = _graph_json(value[len("workflow:"):].rstrip("\0"))
                else:
                    graph = workflow_from_metadata(value)
                if graph is not None:
                    return graph
    except (OSError, ValueError, SyntaxError, TypeError, OverflowError, RecursionError,
            UnicodeError, zlib.error, Image.DecompressionBombError):
        return None
    return None
