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
    return value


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
            for value in image.getexif().values():
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="replace")
                if isinstance(value, str) and value.startswith("workflow:"):
                    graph = _graph_json(value[len("workflow:"):].rstrip("\0"))
                    if graph is not None:
                        return graph
    except (OSError, ValueError, SyntaxError, TypeError, OverflowError, RecursionError,
            UnicodeError, zlib.error, Image.DecompressionBombError):
        return None
    return None
