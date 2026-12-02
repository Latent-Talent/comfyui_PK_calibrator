"""Server-local Civitai credential. Never serialize into datasets or workflows."""
import os
import hashlib
import stat
import tempfile
from pathlib import Path
import folder_paths


def key_path():
    # Keep secrets outside ComfyUI-served user/model directories and scope them to this installation.
    user_dir = str(Path(folder_paths.get_user_directory()).resolve())
    scope = hashlib.sha256(user_dir.encode("utf-8")).hexdigest()[:20]
    root = Path(os.environ.get("APPDATA") or Path.home()) if os.name == "nt" else Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "comfyui_pk_calibrator" / scope / "civitai.key"


def checked(value):
    if not isinstance(value, str):
        raise ValueError("Provide a valid Civitai API key.")
    key = value.strip()
    if not key or len(key) > 512 or any(not 33 <= ord(c) <= 126 for c in key):
        raise ValueError("Provide a valid Civitai API key.")
    return key


def saved_key():
    path = key_path()
    if not path.exists() and not path.is_symlink():
        return ""
    if path.is_symlink() or not path.is_file():
        raise OSError("Invalid credential file.")
    if os.name == "posix" and stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise OSError("Credential file permissions must be private (0600).")
    with path.open("r", encoding="utf-8") as stream:
        return checked(stream.read(513))


def save_key(value):
    key = checked(value)
    path = key_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.parent.is_symlink() or path.is_symlink():
        raise OSError("Invalid credential location.")
    if os.name == "posix":
        path.parent.chmod(0o700)
    fd, tmp = tempfile.mkstemp(prefix=".civitai_", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(key)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def clear_key():
    key_path().unlink(missing_ok=True)


def status():
    return {"saved": bool(saved_key()),
            "environment": bool(os.environ.get("CIVITAI_API_KEY", "").strip())}


def resolve_key(explicit=""):
    if not isinstance(explicit, str):
        raise ValueError("Provide a valid Civitai API key.")
    return checked(explicit.strip() or saved_key() or os.environ.get("CIVITAI_API_KEY", ""))
