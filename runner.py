"""Shared calibration runner for ComfyUI; upstream files are never modified."""
from __future__ import annotations
import gc
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from uuid import uuid4

import folder_paths
import comfy.model_management as mm
from comfy.utils import ProgressBar

METHODS = ("ridge", "ridge_norm", "procrustes", "procrustes_norm")
QUALITY = {"quick test": (200, 20), "production": (2000, 150), "extended": (10000, 500)}
EMPTY = "(no models found)"

def models():
    result = {}
    for group in ("text_encoders", "clip"):
        try:
            names = folder_paths.get_filename_list(group)
        except (KeyError, ValueError):
            continue
        for name in names:
            if not name.lower().endswith(".safetensors"):
                continue
            path = folder_paths.get_full_path(group, name)
            if path and Path(path).is_file():
                path = Path(path).resolve()
                if name in result and result[name] != path:
                    result[group + ":" + name] = path
                else:
                    result[name] = path
    return result

def choices():
    return sorted(models()) or [EMPTY]

def upstream():
    root = Path(__file__).resolve().parent.parent
    preferred = root / "ComfyUI-PlatoKeys"
    for candidate in [preferred, *sorted(root.iterdir())]:
        if (candidate / "scripts/calibrate_comfy.py").is_file() and (candidate / "plato_keys/format.py").is_file():
            return candidate
    raise RuntimeError("Install Nynxz/ComfyUI-PlatoKeys in custom_nodes first.")

def clip_types(auto=False):
    from comfy.sd import CLIPType
    return (["auto"] if auto else []) + sorted(x.name.lower() for x in CLIPType)

def stop(proc):
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
    except ProcessLookupError:
        pass

def run(source, target, preset="krea2", source_clip_type="qwen_image",
        quality="custom", method="ridge", num_prompts=2000, val_prompts=150,
        batch_size=1, max_length=256, save_dtype="fp16", seed=42, output_name="",
        source_layers="", lora_rank=64, lora_epochs=3, lora_lr=0.0001,
        lora_batch=256, lora_device="auto", custom_prompts="", target_clip_type="auto",
        prompts_file="", cache_directory="", target_layers="", concat_source_layers=False,
        append_hf_prompts=False, prepared=False, on_event=None, on_publish=None,
        execution_mode="native", check_cancel=None):
    if execution_mode not in ("native","isolated"):
        raise ValueError("Invalid calibration execution mode.")
    check=check_cancel or mm.throw_exception_if_processing_interrupted
    available = models()
    if source not in available or target not in available:
        raise ValueError("Choose existing source and target checkpoints.")
    src, tgt = available[source], available[target]
    if src == tgt:
        raise ValueError("Source and target must differ.")
    if quality in QUALITY:
        num_prompts, val_prompts = QUALITY[quality]
    if not 0 < val_prompts < num_prompts:
        raise ValueError("Validation count must be positive and smaller than prompt count.")
    if preset not in ("krea2", "moss_image") or method not in (*METHODS, "ridge_lora", "all"):
        raise ValueError("Unsupported preset or method.")
    if source_clip_type not in clip_types() or target_clip_type not in clip_types(True):
        raise ValueError("Unsupported CLIP type in this ComfyUI installation.")
    if custom_prompts.strip() and prompts_file.strip():
        raise ValueError("Provide inline prompts or a prompt file, not both.")
    def parse_layers(raw):
        raw = raw.strip().lower()
        if raw in ("", "auto"):
            return None
        if raw == "last":
            return raw
        value = json.loads(raw)
        if type(value) is int:
            return str(value)
        if isinstance(value, list) and value and all(type(v) is int for v in value):
            return json.dumps(value)
        raise ValueError("Layer override must be auto, last, an integer or a JSON integer list.")
    sl, tl = parse_layers(source_layers), parse_layers(target_layers)
    if preset == "krea2" and not tl and sl and (not sl.startswith("[") or len(json.loads(sl)) != 12):
        raise ValueError("Default Krea2 needs 12 source taps; use auto or a 12-element list.")
    if preset == "krea2" and concat_source_layers:
        raise ValueError("Krea2 normally needs independently projected layers, not concatenation.")
    root = upstream()
    prefix = output_name.strip() or re.sub(r"[^A-Za-z0-9_.-]", "_", f"{src.stem}_to_{tgt.stem}_{preset}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,180}", prefix) or prefix in (".", ".."):
        raise ValueError("Use a safe output name, 1–180 characters.")
    dest_root = Path(folder_paths.models_dir) / "plato_keys"
    name = prefix + "_" + uuid4().hex[:10]
    dest = dest_root / preset / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage_root = dest_root.parent / ".plato_calibration_staging"
    stage_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(cache_directory).expanduser().resolve() if cache_directory.strip() else stage_root
    scratch.mkdir(parents=True, exist_ok=True)
    logs = Path(folder_paths.get_output_directory()) / "plato_calibration_logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / (name + ".log")
    with tempfile.TemporaryDirectory(dir=stage_root, prefix="keys_") as stage, tempfile.TemporaryDirectory(dir=scratch, prefix="plato_") as cache:
        export = Path(stage) / "export"
        export.mkdir()
        script = root / "scripts/calibrate_comfy.py"
        cmd = [sys.executable, "-u", str(script), "--comfy", str(Path(folder_paths.__file__).resolve().parent),
               "--source", str(src), "--target", str(tgt), "--preset", preset,
               "--source-clip-type", source_clip_type, "--num-prompts", str(num_prompts),
               "--val-prompts", str(val_prompts), "--batch-size", str(batch_size),
               "--max-length", str(max_length), "--save-dtype", save_dtype,
               "--seed", str(seed), "--out-dir", str(export), "--prefix", prefix]
        if target_clip_type != "auto":
            cmd += ["--target-clip-type", target_clip_type]
        if sl:
            cmd += ["--source-layers", sl]
        if tl:
            cmd += ["--target-layers", tl]
        if concat_source_layers:
            cmd += ["--concat-source-layers"]
        if custom_prompts.strip():
            p = Path(cache) / "prompts.txt"
            p.write_text(custom_prompts.strip() + "\n", encoding="utf-8")
            cmd += ["--prompts-file", str(p)]
        elif prompts_file.strip():
            p = Path(prompts_file).expanduser().resolve()
            if not p.is_file() or p.suffix.lower() not in (".txt", ".jsonl"):
                raise ValueError("Prompt file must exist and be .txt or .jsonl.")
            cmd += ["--prompts-file", str(p)]
        native_args=cmd[3:].copy()
        residual_args=["--rank",str(lora_rank),"--epochs",str(lora_epochs),"--lr",str(lora_lr),
                       "--train-batch",str(lora_batch),"--fit-device",lora_device]
        if method == "ridge_lora":
            cmd[2] = str(Path(__file__).with_name("lora_calibrate.py"))
            cmd += ["--upstream", str(root), *residual_args]
        if prepared:
            cmd[2] = str(Path(__file__).with_name("prepared_calibrate.py"))
            if method == "ridge_lora":
                cmd.append("--ridge-lora")
            else:
                cmd += ["--upstream", str(root)]
        elif append_hf_prompts and (custom_prompts.strip() or prompts_file.strip()):
            # Mix in the child process so streaming is logged and cancellable.
            cmd[2] = str(Path(__file__).with_name("prompt_mix.py"))
            if method == "ridge_lora":
                cmd.append("--ridge-lora")
            else:
                cmd += ["--upstream", str(root)]
        env = dict(os.environ, TMPDIR=cache, TEMP=cache, TMP=cache, PYTHONUNBUFFERED="1")
        mm.throw_exception_if_processing_interrupted()
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        bar = ProgressBar(100) if on_event is None else None
        if on_event: on_event(progress=0,log_path=str(log_path),message="Loading and encoding calibration prompts.")
        last = 0
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            log.write(json.dumps({"execution_mode":execution_mode,"command":cmd}) + "\n")
            print(f"[Plato calibration] Log: {log_path}", flush=True)

            def emit(line):
                nonlocal last
                for part in str(line).splitlines():
                    print("[Plato calibration] " + part, flush=True)
                    log.write(part+"\n")
                    m = re.search(r"\[(src|tgt)\]\s+(\d+)/(\d+) prompts", part)
                    l = re.search(r"\[lora\] (\d+)/(\d+) epochs", part)
                    progress=last
                    message=None
                    if "Loading source CLIP" in part:message="Loading source encoder."
                    elif "Loading target CLIP" in part:message="Loading target encoder."
                    if m:
                        progress=(0 if m[1]=="src" else 35)+int(35*int(m[2])/max(1,int(m[3])))
                        message=("Encoding source" if m[1]=="src" else "Encoding target")+f" · {m[2]}/{m[3]}"
                    elif "Target encoding done" in part:
                        progress=70;message="Fitting keys."
                    elif l:
                        progress=80+int(19*int(l[1])/max(1,int(l[2])))
                        message=f"Fitting Ridge LoRA · {l[1]}/{l[2]}"
                    elif "saved " in part:progress=min(99,max(72,last+5))
                    if progress>last:
                        if bar:bar.update_absolute(progress,100)
                        last=progress
                    if on_event:on_event(progress=last,line=part,**({"message":message} if message else {}))
            if execution_mode=="native":
                from .native_calibrate import run_native
                emit("Native calibration: using the server's ComfyUI model manager.")
                run_native(root,native_args,cache,prepared=prepared,
                           mix=bool(append_hf_prompts and (custom_prompts.strip() or prompts_file.strip())),
                           residual=method=="ridge_lora",residual_args=residual_args,emit=emit,check=check)
            else:
                q=queue.Queue()
                proc=subprocess.Popen(cmd,cwd=str(root),env=env,stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,text=True,encoding="utf-8",
                                      errors="replace",start_new_session=os.name=="posix")
                def read():
                    try:
                        for line in proc.stdout:q.put(line)
                    finally:q.put(None)
                thread=threading.Thread(target=read,daemon=True)
                thread.start()
                try:
                    while True:
                        check()
                        try:line=q.get(timeout=0.25)
                        except queue.Empty:continue
                        if line is None:break
                        emit(line)
                    while proc.poll() is None:
                        check()
                        try:proc.wait(timeout=0.25)
                        except subprocess.TimeoutExpired:pass
                    if proc.returncode:raise RuntimeError(f"Calibration failed ({proc.returncode}). See {log_path}")
                finally:
                    stop(proc)
                    thread.join(timeout=5)
                    proc.stdout.close()
        check()
        expected = (*METHODS, "ridge_lora") if method == "ridge_lora" else METHODS
        for m in expected:
            p = export / f"{prefix}_{m}.safetensors"
            if not p.is_file() or not p.stat().st_size:
                raise RuntimeError(f"Missing output {p.name}. See {log_path}")
        metrics = export / f"{prefix}_metrics.json"
        if not metrics.is_file():
            raise RuntimeError(f"Missing metrics. See {log_path}")
        if on_publish: on_publish()
        shutil.copy2(log_path, export / "calibration.log")
        export.rename(dest)
    if bar: bar.update_absolute(100, 100)
    if on_event: on_event(progress=100,message="Key files exported.")
    paths = {m: dest / f"{prefix}_{m}.safetensors" for m in expected}
    report = (dest / f"{prefix}_metrics.json").read_text(encoding="utf-8")
    return paths, log_path, report
