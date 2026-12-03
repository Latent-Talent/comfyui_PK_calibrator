"""Explicit, fast-forward-only updates of this extension's Git checkout."""
from pathlib import Path
import os
import re
import subprocess

ROOT=Path(__file__).resolve().parent
UPSTREAM="https://github.com/Latent-Talent/comfyui_PK_calibrator.git"
REMOTE_REF="refs/pk-calibrator/update-main"
SHA=re.compile(r"^[0-9a-f]{40}$")
OFFICIAL_ORIGINS={
    "https://github.com/latent-talent/comfyui_pk_calibrator",
    "https://github.com/latent-talent/comfyui_pk_calibrator.git",
    "git@github.com:latent-talent/comfyui_pk_calibrator.git",
    "ssh://git@github.com/latent-talent/comfyui_pk_calibrator.git",
}


class UpdateError(RuntimeError):
    pass


def git(*args,root=ROOT,timeout=8,allowed=(0,)):
    env=os.environ.copy()
    # Never inherit an unrelated repository location or interactive prompts.
    for key in ("GIT_DIR","GIT_WORK_TREE","GIT_INDEX_FILE","GIT_COMMON_DIR",
                "GIT_OBJECT_DIRECTORY","GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        env.pop(key,None)
    env.update(GIT_TERMINAL_PROMPT="0",GCM_INTERACTIVE="Never",GIT_OPTIONAL_LOCKS="0")
    try:
        result=subprocess.run(
            ["git","-c","core.hooksPath="+os.devnull,"-c","submodule.recurse=false",*args],
            cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace",
            timeout=timeout,check=False,
        )
    except FileNotFoundError:
        raise UpdateError("Git is not installed or is not on the ComfyUI server's PATH.") from None
    except subprocess.TimeoutExpired:
        raise UpdateError("Git operation timed out. Check network connectivity and try again.") from None
    except OSError:
        raise UpdateError("Could not run Git in the extension directory.") from None
    if result.returncode not in allowed:
        # Do not expose remote URLs containing credentials or local environment details.
        raise UpdateError("Git "+args[0]+" failed. Check the checkout and network, or update manually.") 
    return result


def head(root=ROOT):
    value=git("rev-parse","--verify","HEAD",root=root).stdout.strip()
    if not SHA.fullmatch(value):
        raise UpdateError("Could not determine the installed commit.")
    return value


def checkout(root=ROOT):
    try:
        top=git("rev-parse","--show-toplevel",root=root).stdout.strip()
    except UpdateError:
        raise UpdateError("This installation is not an independent Git checkout, or Git is unavailable. Update manually.") from None
    if Path(top).resolve()!=Path(root).resolve():
        raise UpdateError("This installation is not an independent Git checkout. Update manually.")
    local=head(root)
    branch=git("symbolic-ref","--quiet","--short","HEAD",root=root,allowed=(0,1)).stdout.strip()
    origin=git("remote","get-url","origin",root=root,allowed=(0,2,128)).stdout.strip()
    dirty=bool(git("status","--porcelain=v1","--untracked-files=normal",root=root).stdout)
    # Also reject a merge/rebase/cherry-pick in progress even if status is clean.
    markers=("MERGE_HEAD","CHERRY_PICK_HEAD","REVERT_HEAD","rebase-merge","rebase-apply","sequencer","BISECT_START")
    in_progress=False
    for marker in markers:
        path=Path(git("rev-parse","--git-path",marker,root=root).stdout.strip())
        if not path.is_absolute():
            path=Path(root)/path
        if path.exists():
            in_progress=True
            break
    reason=""
    if origin.rstrip("/").lower() not in OFFICIAL_ORIGINS:
        reason="Origin is not the official Plato Key calibrator repository. Update manually."
    elif branch!="main":
        reason="Switch to the main branch manually before using the updater."
    elif dirty or in_progress:
        reason="Local changes or an unfinished Git operation exist. Commit or resolve them manually first."
    return local,reason


def ancestor(a,b,root=ROOT):
    return git("merge-base","--is-ancestor",a,b,root=root,allowed=(0,1)).returncode==0


def fetch_latest(root=ROOT):
    # Only a private reference is updated; no checkout, tags, hooks or submodules.
    git("fetch","--no-tags","--no-recurse-submodules","--no-write-fetch-head",
        UPSTREAM,"+refs/heads/main:"+REMOTE_REF,root=root,timeout=60)
    value=git("rev-parse","--verify",REMOTE_REF,root=root).stdout.strip()
    if not SHA.fullmatch(value):
        raise UpdateError("Could not determine the latest official commit.")
    return value


def check(root=ROOT,running=None):
    local,reason=checkout(root)
    if running and local!=running:
        return dict(status="restart_required",installed=local,running=running,latest=None,
                    message="Files have changed since ComfyUI started. Restart ComfyUI manually.")
    if reason:
        return dict(status="blocked",installed=local,running=running,latest=None,message=reason)
    latest=fetch_latest(root)
    if local==latest:
        status,message="current","Up to date."
    elif ancestor(local,latest,root):
        status,message="available","An update is available."
    elif ancestor(latest,local,root):
        status,message="blocked","Local main is ahead of the official branch. Update manually."
    else:
        status,message="blocked","Local main and the official branch have diverged. Update manually."
    return dict(status=status,installed=local,running=running,latest=latest,message=message)


def install(expected,latest,root=ROOT):
    if not isinstance(expected,str) or not SHA.fullmatch(expected) or not isinstance(latest,str) or not SHA.fullmatch(latest):
        raise UpdateError("Check for updates before installing.")
    local,reason=checkout(root)
    if reason:
        raise UpdateError(reason)
    if local!=expected:
        raise UpdateError("The local checkout changed. Check for updates again.")
    remote=fetch_latest(root)
    if remote!=latest:
        raise UpdateError("The official branch changed since the check. Check for updates again.")
    local,reason=checkout(root)
    if reason or local!=expected:
        raise UpdateError(reason or "The local checkout changed. Check for updates again.")
    if not ancestor(local,remote,root):
        raise UpdateError("Not a fast-forward update. Update manually.")
    if local!=remote:
        git("merge","--ff-only","--no-edit","--no-overwrite-ignore",remote,root=root,timeout=60)
    installed=head(root)
    if installed!=remote:
        raise UpdateError("Could not verify the installed commit. Inspect the checkout manually.")
    return installed
