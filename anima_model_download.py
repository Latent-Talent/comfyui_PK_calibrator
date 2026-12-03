"""Explicit, verified downloads of the three official Anima benchmark assets."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request,urlopen
import folder_paths

BASE="https://huggingface.co/circlestone-labs/Anima/resolve/main/split_files/"
ASSETS={
    "model":("diffusion_models","anima-base-v1.0.safetensors","bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",4_200_000_000),
    "clip":("text_encoders","qwen_3_06b_base.safetensors","cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",1_200_000_000),
    "vae":("vae","qwen_image_vae.safetensors","a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",260_000_000),
}


def installed():
    result={}
    for role,(category,name,_,_) in ASSETS.items():
        # Include existing nested model directories; never move or overwrite them.
        candidates=folder_paths.get_filename_list(category)
        matches=sorted(x for x in candidates if Path(x).name==name and folder_paths.get_full_path(category,x))
        if matches:result[role]=name if name in matches else matches[0]
    return result


def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()


def download_one(role,notify,cancel):
    category,name,expected,estimate=ASSETS[role]
    prior=installed().get(role)
    if prior:return prior
    dest=None
    for folder in folder_paths.get_folder_paths(category):
        path=Path(folder)
        try:
            path.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(path).free<estimate+64*1024*1024:continue
            fd,temp=tempfile.mkstemp(prefix=".pk-anima-",suffix=".partial",dir=path)
            os.close(fd)
            dest=path/name
            break
        except OSError:continue
    if dest is None:raise RuntimeError("No writable configured "+category+" directory with sufficient free disk space.")
    try:
        h=hashlib.sha256();received=0
        req=Request(BASE+category+"/"+name,headers={"User-Agent":"ComfyUI-PK-Calibrator/Anima","Accept-Encoding":"identity"})
        with urlopen(req,timeout=45) as response,open(temp,"wb") as out:
            length=response.headers.get("Content-Length")
            total=int(length) if length and length.isdigit() else estimate
            if total>estimate+64*1024*1024:raise RuntimeError("Unexpected download size for "+name)
            if shutil.disk_usage(dest.parent).free<total+32*1024*1024:raise RuntimeError("Insufficient free disk space.")
            while not cancel():
                block=response.read(1024*1024)
                if not block:break
                received+=len(block)
                if received>estimate+64*1024*1024:raise RuntimeError("Unexpected download size for "+name)
                out.write(block);h.update(block);notify(role,received,total)
            out.flush();os.fsync(out.fileno())
        if cancel():raise InterruptedError("Download cancelled.")
        if h.hexdigest()!=expected:raise RuntimeError("SHA-256 verification failed for "+name+". No file installed.")
        # Atomic no-overwrite publish on the same filesystem. Refuse unsupported
        # hard-link filesystems rather than replacing an existing model.
        try:os.link(temp,dest)
        except FileExistsError:
            if digest(dest)!=expected:raise RuntimeError("A different file appeared at the destination; nothing overwritten.")
        return name
    finally:
        Path(temp).unlink(missing_ok=True)
