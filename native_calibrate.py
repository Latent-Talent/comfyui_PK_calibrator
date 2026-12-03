"""Run upstream calibration on the real ComfyUI model manager.

Use a private upstream module instance, not global monkeypatches of ComfyUI
model management or a synthetic registry entry. Native models are visible
to memory monitors that read current_loaded_models.
"""
import builtins
from contextlib import contextmanager
from functools import partial, wraps
import gc
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import threading
import uuid

import comfy.model_management as mm
import comfy.utils as utils

from .prepared_calibrate import prepared_prompts
from .prompt_mix import mix_prompts
from . import lora_calibrate


class Scratch:
    """Module-local tempfile adapter, never changes process-wide tempdir/env."""
    def __init__(self, directory):
        self.directory=directory

    def mkdtemp(self,*args,**kwargs):
        if kwargs.get("dir") is None and len(args)<3: kwargs["dir"]=self.directory
        return tempfile.mkdtemp(*args,**kwargs)

    def TemporaryDirectory(self,*args,**kwargs):
        if kwargs.get("dir") is None and len(args)<3: kwargs["dir"]=self.directory
        return tempfile.TemporaryDirectory(*args,**kwargs)

    def __getattr__(self,name):
        return getattr(tempfile,name)


@contextmanager
def quiet_progress(check):
    owner=threading.get_ident()
    prior=utils.PROGRESS_BAR_HOOK
    def hook(*args,**kwargs):
        if threading.get_ident()==owner:
            check()
        elif prior is not None:
            return prior(*args,**kwargs)
    utils.set_progress_bar_global_hook(hook)
    try:yield
    finally:
        if utils.PROGRESS_BAR_HOOK is hook:utils.set_progress_bar_global_hook(prior)


def run_native(root,argv,cache,*,prepared=False,mix=False,residual=False,
               residual_args=(),emit=print,check=None):
    check=check or mm.throw_exception_if_processing_interrupted
    root=Path(root).resolve()
    # Keep the installed upstream package discoverable. Do not change sys.argv,
    # cwd, global stdout, environment, or shared upstream function bindings.
    added_path=str(root) not in sys.path
    if added_path:sys.path.insert(0,str(root))
    name="_pk_calibration_"+uuid.uuid4().hex
    spec=importlib.util.spec_from_file_location(name,root/"scripts/calibrate_comfy.py")
    if spec is None or spec.loader is None:raise RuntimeError("Cannot import upstream calibrator.")
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    def output(*args,sep=" ",end="\n",**kwargs):
        check()
        if kwargs.get("file") not in (None,sys.stdout,sys.stderr):
            return builtins.print(*args,sep=sep,end=end,**kwargs)
        emit(sep.join(str(x) for x in args).rstrip("\n"))
    def checked(fn):
        @wraps(fn)
        def call(*args,**kwargs):
            check()
            result=fn(*args,**kwargs)
            check()
            return result
        return call
    try:
        spec.loader.exec_module(module)
        # Ensure the actual source installation supplied the supporting modules;
        # generic top-level "scripts" packages can collide with other extensions.
        corpus=importlib.import_module("scripts.prompt_corpus")
        if Path(corpus.__file__).resolve()!=root/"scripts/prompt_corpus.py":
            raise RuntimeError("Conflicting scripts.prompt_corpus module. Use isolated calibration.")
        for key in ("_load_comfy_clip","_encode_comfy_batches","_tokenize_prompt_ids","_inner_clip_models",
                    "SufficientStats","_fit_multilayer_and_export","parse_args","main","gather_calibration_prompts"):
            if not hasattr(module,key):raise RuntimeError("Unsupported upstream calibration version; missing "+key+". Use isolated calibration.")
        module.print=output
        module.tempfile=Scratch(cache)
        parsed=module.parse_args(list(argv))
        if prepared:
            def gather(*args,**kwargs):
                check()
                values,label=prepared_prompts(*args,**kwargs)
                import json
                with Path(kwargs["prompts_file"]).open(encoding="utf-8") as stream:
                    validation=sum(json.loads(line).get("prepared_split")=="validation" for line in stream if line.strip())
                if validation!=parsed.val_prompts:raise ValueError("Prepared validation count differs from requested count.")
                return values,label
            module.gather_calibration_prompts=gather
        elif mix:
            module.gather_calibration_prompts=checked(partial(mix_prompts,corpus))
        else:
            module.gather_calibration_prompts=checked(module.gather_calibration_prompts)
        module._load_comfy_clip=checked(module._load_comfy_clip)
        module._tokenize_prompt_ids=checked(module._tokenize_prompt_ids)
        encode=module._encode_comfy_batches
        def encode_checked(clip,*args,**kwargs):
            check()
            # Upstream calls inner.forward directly, bypassing forward hooks.
            # Wrap only these newly loaded encoder instances, for this pass.
            inners=module._inner_clip_models(clip.cond_stage_model)
            restores=[]
            try:
                for inner in inners:
                    had="forward" in vars(inner)
                    original=vars(inner).get("forward")
                    inner.forward=checked(inner.forward)
                    restores.append((inner,had,original))
                return encode(clip,*args,**kwargs)
            finally:
                for inner,had,original in reversed(restores):
                    if had:inner.forward=original
                    else:del inner.forward
        module._encode_comfy_batches=encode_checked
        stats=module.SufficientStats
        class CheckedStats(stats):
            def update(self,*args,**kwargs):
                check()
                return super().update(*args,**kwargs)
        module.SufficientStats=CheckedStats
        for key in ("fit_ridge","fit_procrustes","_fit_multilayer_and_export"):
            if hasattr(module,key):setattr(module,key,checked(getattr(module,key)))
        with quiet_progress(check):
            check()
            if residual:
                code=lora_calibrate.main(["--upstream",str(root),*residual_args,*argv],
                                         upstream_module=module,scratch=cache,check=check,emit=output)
            else:code=module.main(list(argv))
            if code not in (None,0):raise RuntimeError("Native calibration failed ("+str(code)+").")
            check()
    finally:
        # A failed native run must not leave an encoder resident or a private
        # module registered. The worker reservation is released by its owner.
        sys.modules.pop(name,None)
        if added_path and str(root) in sys.path:sys.path.remove(str(root))
        try:mm.unload_all_models()
        finally:
            gc.collect()
            mm.soft_empty_cache()
