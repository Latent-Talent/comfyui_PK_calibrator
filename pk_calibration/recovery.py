"""Preserve a completed base ridge key when optional refinement fails."""
import json
import shutil
from pathlib import Path
from .format import load_key
from .registry import resolve_target


def recover_ridge(export,destination,prefix,preset,log_path):
    import torch
    export,destination=Path(export),Path(destination)
    path=export/f"{prefix}_ridge.safetensors"
    if not path.is_file():
        return None
    key=load_key(path)
    if key.meta.method!="ridge" or key.meta.target_preset!=preset:
        raise ValueError("Staged ridge key metadata mismatch")
    resolve_target(key,preset)
    if not key.meta.metrics or not all(torch.isfinite(v).all().item()
                                      for v in (key.weight,key.mu_x,key.mu_y)):
        raise ValueError("Incomplete or nonfinite staged ridge key")
    # Publish only the completed ridge artifact, never partial LoRA factors.
    recovery=export.parent/"ridge_recovery"
    recovery.mkdir()
    shutil.copy2(path,recovery/path.name)
    (recovery/f"{prefix}_metrics.json").write_text(
        json.dumps({"ridge":key.meta.metrics},indent=2,allow_nan=False),encoding="utf-8")
    shutil.copy2(log_path,recovery/"calibration.log")
    (recovery/"RECOVERY.txt").write_text(
        "Base ridge calibration completed. Optional residual refinement failed. "
        "This directory contains only the completed ridge key and its metrics.\n",encoding="utf-8")
    recovery.rename(destination)
    return destination/path.name
