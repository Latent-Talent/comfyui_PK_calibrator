"""Deterministic, stateless selection of one membership from a saved set."""
from functools import lru_cache
import random

ORDERS = ("forward", "reverse", "shuffle", "random", "ping-pong")
BOUNDARIES = ("wrap", "hold")


@lru_cache(maxsize=16)
def shuffled_indices(size, seed):
    values = list(range(size))
    random.Random(seed).shuffle(values)
    return tuple(values)


def select_index(total, position, order="forward", start=1, end=0,
                 seed=42, boundary="wrap", stride=1):
    """Return a one-based stored index and the active range size."""
    if total < 1:
        raise ValueError("The saved prompt set is empty.")
    if position < 0 or stride < 1 or seed < 0:
        raise ValueError("Position and seed must be nonnegative; stride must be positive.")
    if order not in ORDERS or boundary not in BOUNDARIES:
        raise ValueError("Unknown prompt cycling mode.")
    end = total if end == 0 else end
    if not 1 <= start <= end <= total:
        raise ValueError(f"Invalid range: use 1 <= start <= end <= {total} (end=0 means last).")
    size = end - start + 1
    step = position * stride
    period = max(1, 2 * size - 2) if order == "ping-pong" else size
    offset = step % period if boundary == "wrap" else min(step, period - 1)
    if order == "reverse":
        offset = size - 1 - offset
    elif order == "shuffle":
        offset = shuffled_indices(size, seed)[offset]
    elif order == "random":
        # Each queue position is a reproducible random draw; repeats are allowed.
        draw = step if boundary == "wrap" else min(step, size - 1)
        offset = random.Random(f"{seed}:{draw}").randrange(size)
    elif order == "ping-pong":
        offset = min(offset, period - offset)
    return start + offset, size


def load_prompt(lib, name, position, order="forward", start=1, end=0,
                seed=42, boundary="wrap", stride=1, *, include_metadata=False):
    """Read the count and chosen prompt in one SQLite snapshot, without loading a set."""
    if not name or name.startswith("("):
        raise ValueError("Select a saved prompt set in the node.")
    with lib.review_snapshot([name]) as (db, _):
        dataset = db.execute("""SELECT d.id, j.status FROM datasets d
            LEFT JOIN rewrite_jobs j ON d.id=j.dataset_id WHERE d.name=?""", (name,)).fetchone()
        if dataset["status"] not in (None, "complete", "finalized"):
            raise ValueError("Incomplete rewrite dataset: " + name + ". Resume or finalize it first.")
        dsid = dataset["id"]
        total = db.execute("SELECT count(*) FROM memberships WHERE dataset_id=?", (dsid,)).fetchone()[0]
        index, size = select_index(total, position, order, start, end, seed, boundary, stride)
        row = db.execute("""SELECT p.text, m.metadata,m.dataset_id,m.ordinal,m.rowid AS membership_rowid,m.prompt_id FROM memberships m JOIN prompts p ON p.id=m.prompt_id
            WHERE m.dataset_id=? ORDER BY m.ordinal LIMIT 1 OFFSET ?""", (dsid, index - 1)).fetchone()
        if row is None:
            raise ValueError("The selected prompt no longer exists.")
        result = (row["text"], index, total, size, name)
        if include_metadata:
            import json
            return result, dict(json.loads(row["metadata"]), **lib.membership_identity(row))
        return result


def preview_token(result, position, order, start, end, seed, boundary, stride):
    """Bind a workflow edit to both the selection and the original saved text."""
    import hashlib
    import json
    payload = (result, position, order, start, end, seed, boundary, stride)
    return hashlib.sha256(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def apply_preview(result, prompt_preview, edit_token, position, order, start, end, seed, boundary, stride):
    if edit_token and edit_token == preview_token(result, position, order, start, end, seed, boundary, stride):
        if not isinstance(prompt_preview, str):
            raise ValueError("Edited prompt must be text.")
        return (prompt_preview, *result[1:])
    return result
