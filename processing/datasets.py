"""Load bounded, named local datasets or browser-supplied text."""
import json
from ..prompt_collector import set_path, publish, library
from .pipeline import LIMIT

MAX_BYTES = 64 * 1024 * 1024


def parse_text(text, fmt, source):
    rows = []
    # JSONL delimiters are LF (or CRLF), not Unicode line separators inside strings.
    lines = text.split("\n") if fmt == "jsonl" else text.splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if fmt == "jsonl":
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid JSONL in {source}, line {number}.") from None
            if isinstance(row, str):
                row = {"prompt": row}
            if not isinstance(row, dict):
                continue
            prompt = next((row[k] for k in ("prompt", "Prompt", "text", "caption")
                           if isinstance(row.get(k), str)), None)
            if prompt is None:
                continue
            row = dict(row, prompt=prompt)
        else:
            row = {"prompt": line.strip()}
        if len(row["prompt"]) > 32000:
            raise ValueError("A prompt exceeds 32,000 characters.")
        row.setdefault("source", source)
        row["input_set"] = source
        rows.append(row)
        if len(rows) > LIMIT:
            raise ValueError("Maximum input is 50,000 prompts.")
    return rows


def load(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid processing request.")
    names = data.get("sets", [])
    imported = data.get("import_text", "")
    fmt = data.get("import_format", "txt")
    if not isinstance(names, list) or len(names) > 50 or not all(isinstance(n, str) for n in names):
        raise ValueError("Select up to 50 saved sets.")
    if not isinstance(imported, str) or fmt not in ("txt", "jsonl"):
        raise ValueError("Invalid import.")
    total = len(imported.encode("utf-8"))
    rows = []
    lib = library()
    for name in dict.fromkeys(names):
        # SQLite is the source of truth. Do not export/reparse JSONL to process it.
        for row in lib.rows(name):
            row.setdefault("source", name)
            row["input_set"] = name
            total += len(json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")) + 1
            if total > MAX_BYTES:
                raise ValueError("Input exceeds 64 MiB.")
            rows.append(row)
            if len(rows) > LIMIT:
                raise ValueError("Maximum input is 50,000 prompts.")
    if imported:
        if total > MAX_BYTES:
            raise ValueError("Input exceeds 64 MiB.")
        rows.extend(parse_text(imported, fmt, "import"))
    if not rows or len(rows) > LIMIT:
        raise ValueError("Select or import between 1 and 50,000 prompts.")
    return rows


def save(name, rows, report, sources):
    if not rows:
        raise ValueError("No prompts remain after processing.")
    path = set_path(name)
    if path.exists() or path.is_symlink() or library().exists(name):
        raise ValueError("Output set already exists. Choose a new name; the original set is unchanged.")
    # Store provenance per row, and a separate report next to the set.
    publish(name, rows, kind="processed", metadata=dict(report, input_sets=sources))
    report_path = path.with_suffix(".report.json")
    try:
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(dict(report, input_sets=sources), stream, ensure_ascii=False, indent=2)
    except OSError:
        # The report is already stored transactionally in SQLite.
        return True
    return True
