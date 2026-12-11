"""Bounded, in-memory detection of editable workflows in original images."""
import base64
import io
import json
import zlib

from PIL import Image, PngImagePlugin

MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_WORKFLOW_BYTES = 4 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _inflate(data):
    reader = zlib.decompressobj()
    raw = reader.decompress(data, MAX_WORKFLOW_BYTES + 1)
    return raw if len(raw) <= MAX_WORKFLOW_BYTES and reader.eof else None


def _png_metadata(data):
    offset = 8
    while offset + 12 <= len(data):
        size = int.from_bytes(data[offset:offset + 4], "big")
        kind = data[offset + 4:offset + 8]
        end = offset + 12 + size
        if end > len(data) or kind == b"IEND":
            return
        if kind in (b"tEXt", b"zTXt", b"iTXt", b"comf"):
            chunk = data[offset + 8:offset + 8 + size]
            name, sep, value = chunk.partition(b"\0")
            if sep and name.lower() in (b"workflow", b"prompt", b"parameters"):
                key = name.decode("ascii").lower()
                if kind in (b"tEXt", b"comf"):
                    yield key, value, "utf-8"
                elif kind == b"zTXt" and value[:1] == b"\0":
                    raw = _inflate(value[1:])
                    if raw is not None:
                        yield key, raw, "utf-8"
                elif kind == b"iTXt" and len(value) >= 2 and value[1] == 0:
                    flag = value[0]
                    _, sep1, remaining = value[2:].partition(b"\0")
                    _, sep2, payload = remaining.partition(b"\0")
                    if sep1 and sep2 and flag in (0, 1):
                        raw = _inflate(payload) if flag else payload
                        if raw is not None:
                            yield key, raw, "utf-8"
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
    if "links" in graph and graph["links"] is not None and not isinstance(graph["links"], list):
        return None
    if not graph["nodes"]:
        return None
    if not all(isinstance(node, dict) and isinstance(node.get("type"), str)
               for node in graph["nodes"]):
        return None
    # Native ComfyUI supports non-finite values in its JSON importer.
    return value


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
        if value.lower().startswith("workflow:"):
            value = value[len("workflow:"):]
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("nodes"), list):
        try:
            raw = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        except (ValueError, TypeError, RecursionError):
            return None
        return _graph_json(raw)
    for key, nested in value.items():
        if isinstance(key, str) and key.lower() in ("workflow", "comfy"):
            graph = workflow_from_metadata(nested, depth + 1)
            if graph:
                return graph
    return None


def _decode(raw, encoding):
    if len(raw) > MAX_WORKFLOW_BYTES:
        return None
    try:
        return raw.decode(encoding)
    except UnicodeError:
        return raw.decode("latin-1") if encoding == "utf-8" else None


def _metadata_from_bytes(data):
    if len(data) > MAX_IMAGE_BYTES:
        return {}
    metadata = {}
    try:
        if data.startswith(PNG_SIGNATURE):
            for key, raw, encoding in _png_metadata(data):
                value = _decode(raw, encoding)
                if value is not None:
                    metadata[key] = value
            return metadata
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("WEBP", "JPEG", "AVIF"):
                return metadata
            exif = image.getexif()
            values = list(exif.values()) + list(exif.get_ifd(34665).values())
            for value in values:
                if isinstance(value, bytes):
                    if len(value) > MAX_WORKFLOW_BYTES:
                        continue
                    if value.startswith(b"UNICODE\0"):
                        raw = value[8:]
                        enc = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-16-le" if raw[1:2] == b"\0" else "utf-16-be")
                        value = raw.decode(enc, errors="replace")
                    else:
                        value = value.removeprefix(b"ASCII\0\0\0").decode("utf-8", errors="replace")
                if not isinstance(value, str) or len(value) > MAX_WORKFLOW_BYTES:
                    continue
                value = value.strip("\0 \r\n\t")
                key, sep, payload = value.partition(":")
                if sep and key.lower() in ("workflow", "prompt", "parameters"):
                    metadata[key.lower()] = payload
                else:
                    try:
                        nested = json.loads(value)
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(nested, dict):
                        for name in ("workflow", "prompt", "parameters", "comfy"):
                            if name in nested:
                                metadata[name] = nested[name]
    except (OSError, ValueError, SyntaxError, TypeError, OverflowError, RecursionError,
            UnicodeError, zlib.error, Image.DecompressionBombError):
        pass
    return metadata


def workflow_from_bytes(data):
    """Compatibility helper: only a complete editable graph."""
    metadata = _metadata_from_bytes(data)
    value = metadata.get("workflow")
    if isinstance(value, str):
        graph = _graph_json(value)
        if graph is not None:
            return graph
    return workflow_from_metadata(metadata)


def _api_json(value, depth=0):
    if depth > 4:
        return None
    if isinstance(value, str):
        if len(value) > MAX_WORKFLOW_BYTES:
            return None
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    if not isinstance(value, dict) or not value:
        return None
    if all(isinstance(node, dict) and isinstance(node.get("class_type"), str)
           and isinstance(node.get("inputs"), dict) for node in value.values()):
        try:
            raw = json.dumps(value, ensure_ascii=True, separators=(",", ":"))
            return raw if len(raw) <= MAX_WORKFLOW_BYTES else None
        except (TypeError, ValueError, RecursionError):
            return None
    for name in ("prompt", "comfy"):
        if name in value:
            result = _api_json(value[name], depth + 1)
            if result:
                return result
    return None


def import_from_metadata(metadata):
    """Mirror native import precedence: full graph, API graph, then A1111 settings."""
    if not isinstance(metadata, dict):
        return None
    metadata = {key.lower(): value for key, value in metadata.items() if isinstance(key, str)}
    graph = workflow_from_metadata(metadata)
    if graph:
        return {"workflow": graph, "workflow_kind": "graph"}
    api = _api_json(metadata)
    if api:
        return {"workflow": api, "workflow_kind": "api"}
    parameters = metadata.get("parameters")
    if isinstance(parameters, str) and len(parameters.encode("utf-8")) <= MAX_WORKFLOW_BYTES:
        # Same basic marker as the native A1111 importer; do not mistake plain prompts for settings.
        marker = parameters.rfind("\nSteps:")
        if marker > 0 and ":" in parameters[marker:]:
            # Hand the native importer a tiny metadata-only PNG, not the original pixels.
            info = PngImagePlugin.PngInfo()
            info.add_itxt("parameters", parameters)
            output = io.BytesIO()
            Image.new("RGB", (1, 1)).save(output, format="PNG", pnginfo=info)
            return {"workflow": base64.b64encode(output.getvalue()).decode("ascii"),
                    "workflow_kind": "parameters"}
    return None


def import_from_bytes(data):
    return import_from_metadata(_metadata_from_bytes(data))
