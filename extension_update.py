"""Explicit, fast-forward-only updates of this extension's Git checkout."""
from pathlib import Path
import os
import re
import subprocess

ROOT=Path(__file__).resolve().parent
UPSTREAM="https://github.com/Latent-Talent/comfyui_PK_calibrator.git"
REMOTE_REF="refs/pk-calibrator/update-target"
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


def branch_name(root=ROOT):
    return git("symbolic-ref","--quiet","--short","HEAD",root=root,allowed=(0,1)).stdout.strip()


def checkout(root=ROOT):
    try:
        top=git("rev-parse","--show-toplevel",root=root).stdout.strip()
    except UpdateError:
        raise UpdateError("This installation is not an independent Git checkout, or Git is unavailable. Update manually.") from None
    if Path(top).resolve()!=Path(root).resolve():
        raise UpdateError("This installation is not an independent Git checkout. Update manually.")
    local=head(root)
    branch=branch_name(root)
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
    elif not branch:
        reason="Detached HEAD. Switch to a branch manually before using the updater."
    elif dirty or in_progress:
        reason="Local changes or an unfinished Git operation exist. Commit or resolve them manually first."
    return local,reason


def ancestor(a,b,root=ROOT):
    return git("merge-base","--is-ancestor",a,b,root=root,allowed=(0,1)).returncode==0


def official_branches(root=ROOT):
    result={}
    for line in git("ls-remote","--heads",UPSTREAM,root=root,timeout=60).stdout.splitlines():
        sha,sep,ref=line.partition("\t")
        if sep and SHA.fullmatch(sha) and ref.startswith("refs/heads/"):
            result[ref[len("refs/heads/"):]]=sha
    if not result:
        raise UpdateError("No official branches found.")
    return result


def validate_branch(branch,root=ROOT):
    if not isinstance(branch,str) or not branch or branch.startswith("-") or "@{" in branch:
        raise UpdateError("Invalid branch name.")
    if git("check-ref-format","refs/heads/"+branch,root=root,allowed=(0,1)).returncode:
        raise UpdateError("Invalid branch name.")


def fetch_latest(root=ROOT,branch="main"):
    validate_branch(branch,root)
    # Only a private reference is updated; no checkout, tags, hooks or submodules.
    git("fetch","--no-tags","--no-recurse-submodules","--no-write-fetch-head",
        UPSTREAM,"+refs/heads/"+branch+":"+REMOTE_REF,root=root,timeout=60)
    value=git("rev-parse","--verify",REMOTE_REF,root=root).stdout.strip()
    if not SHA.fullmatch(value):
        raise UpdateError("Could not determine the latest official commit.")
    return value


def check(root=ROOT,running=None,running_branch=None):
    local,reason=checkout(root)
    branch=branch_name(root)
    base=dict(installed=local,running=running,branch=branch,branches={},can_switch=False)
    if (running and local!=running) or (running_branch is not None and branch!=running_branch):
        return dict(base,status="restart_required",latest=None,
                    message="Checkout changed since ComfyUI started. Restart ComfyUI.")
    if reason:
        return dict(base,status="blocked",latest=None,message=reason)
    branches=official_branches(root)
    base.update(branches=branches,can_switch=True)
    if branch not in branches:
        return dict(base,status="blocked",latest=None,message="Current branch is not an official remote branch. Select an official branch or update manually.")
    latest=fetch_latest(root,branch)
    branches[branch]=latest
    if local==latest:
        status,message="current","Up to date."
    elif ancestor(local,latest,root):
        status,message="available","An update is available."
    elif ancestor(latest,local,root):
        status,message="blocked","Local branch is ahead of the official branch. Update manually."
    else:
        status,message="blocked","Local branch and the official branch have diverged. Update manually."
    return dict(base,status=status,latest=latest,message=message)


def validate_sha_pair(expected,latest):
    if not isinstance(expected,str) or not SHA.fullmatch(expected) or not isinstance(latest,str) or not SHA.fullmatch(latest):
        raise UpdateError("Check for updates before changing branches or installing.")


def verify_checkout(expected,branch,root):
    local,reason=checkout(root)
    if reason:
        raise UpdateError(reason)
    if local!=expected or branch_name(root)!=branch:
        raise UpdateError("The local checkout changed. Check for updates again.")
    return local


def install(expected,latest,root=ROOT,branch=None):
    validate_sha_pair(expected,latest)
    branch=branch if branch is not None else branch_name(root)
    validate_branch(branch,root)
    local=verify_checkout(expected,branch,root)
    remote=fetch_latest(root,branch)
    if remote!=latest:
        raise UpdateError("The official branch changed since the check. Check for updates again.")
    verify_checkout(expected,branch,root)
    if not ancestor(local,remote,root):
        raise UpdateError("Not a fast-forward update. Update manually.")
    if local!=remote:
        git("merge","--ff-only","--no-edit","--no-overwrite-ignore",remote,root=root,timeout=60)
    installed=head(root)
    if installed!=remote:
        raise UpdateError("Could not verify the installed commit. Inspect the checkout manually.")
    return installed


def switch_branch(expected,latest,source,target,root=ROOT):
    validate_sha_pair(expected,latest)
    validate_branch(source,root)
    validate_branch(target,root)
    if source==target:
        raise UpdateError("That branch is already selected.")
    verify_checkout(expected,source,root)
    remote=fetch_latest(root,target)
    if remote!=latest:
        raise UpdateError("The official branch changed since the check. Check again.")
    verify_checkout(expected,source,root)
    existing=git("show-ref","--verify","--hash","refs/heads/"+target,root=root,allowed=(0,1,128))
    if existing.returncode==0:
        local_target=existing.stdout.strip()
        if not SHA.fullmatch(local_target) or not ancestor(local_target,remote,root):
            raise UpdateError("The destination branch has local commits or diverged. Switch manually.")
        git("switch","--no-guess","--no-overwrite-ignore",target,root=root,timeout=60)
        if local_target!=remote:
            git("merge","--ff-only","--no-edit","--no-overwrite-ignore",remote,root=root,timeout=60)
    else:
        git("switch","--no-overwrite-ignore","--no-track","-c",target,remote,root=root,timeout=60)
    if head(root)!=remote or branch_name(root)!=target:
        raise UpdateError("Could not verify the selected branch. Inspect the checkout manually.")
    return remote
