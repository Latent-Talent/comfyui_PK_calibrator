"""Text-only native Qwen4 donor bridge (no second implementation of the LLM)."""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
from pathlib import Path
import struct
import sys
import types

import torch

LOG=logging.getLogger(__name__)
CONTRACT="qwen4_hc_mean_final_mixer_v1"
PRESETS={"krea2","moss_image"}
CUT="_pk_qwen4_prefix_cut"


def is_native(clip):
    return callable(getattr(clip,"pk_source_info",None)) and callable(getattr(clip,"pk_hidden_state_session",None))


def is_bundle(path):
    # Header only; no tensor allocation or custom-node server initialization.
    from safetensors import safe_open
    with safe_open(str(path),framework="pt",device="cpu") as f:
        meta=f.metadata() or {}
        return "qwen4_config_json" in meta and "__qwen4_bundle__.manifest.json" in f.keys()


def checkpoint_signature(path):
    """Cheap portable sampled fingerprint, not a full weight SHA256."""
    path=Path(path)
    size=path.stat().st_size
    h=hashlib.sha256()
    h.update(str(size).encode("ascii"))
    with path.open("rb") as f:
        raw=f.read(8)
        if len(raw)!=8:
            raise ValueError("Incomplete checkpoint header")
        length,=struct.unpack("<Q",raw)
        if not 2<=length<=min(64<<20,size-8):
            raise ValueError("Invalid checkpoint header")
        header=f.read(length)
        if len(header)!=length:
            raise ValueError("Incomplete checkpoint header")
        h.update(header)
        first=8+length
        for offset in (first,first+(size-first)//2,max(first,size-65536)):
            f.seek(offset)
            h.update(f.read(65536))
    return "sampled-sha256:"+h.hexdigest()


def load_worker_clip(path):
    """Import only the installed native qwen4 package in the subprocess.

    Comfy's server/custom-node startup does not run inside this worker.
    Calling its public loader directly avoids importing the API server.
    """
    import folder_paths
    import comfy.sd
    roots=[]
    for parent in folder_paths.get_folder_paths("custom_nodes"):
        root=Path(parent)
        if not root.is_dir():
            continue
        roots.extend(p.resolve() for p in root.iterdir()
                     if p.is_dir() and (p/"qwen4"/"runtime.py").is_file()
                     and (p/"qwen4"/"checkpoint.py").is_file()
                     and (p/"qwen4"/"loader.py").is_file()
                     and (p/"shared_clip_cache.py").is_file())
    roots=list(dict.fromkeys(roots))
    if len(roots)!=1:
        raise RuntimeError("Install exactly one ComfyUI-Native-LLM-API qwen4-dev checkout in custom_nodes for Qwen4 calibration")
    root=roots[0]
    sys.path.insert(0,str(root))
    try:
        loader=importlib.import_module("qwen4.loader")
        if not Path(loader.__file__).resolve().is_relative_to(root):
            raise RuntimeError("A different qwen4 package is already imported in the calibration worker")
        clip=loader.maybe_load({"ckpt_paths":[str(path)],"model_options":{},
                               "clip_type":comfy.sd.CLIPType.QWEN_IMAGE})
    finally:
        sys.path.remove(str(root))
    if not is_native(clip) or clip.pk_source_info().get("contract")!=CONTRACT:
        raise RuntimeError("Update ComfyUI-Native-LLM-API to the qwen4-dev PK feature interface")
    return clip


def raw_tokens(clip,formatted,strip_mode=""):
    # Bypass Qwen4's LLM chat template: the target preset already supplied it.
    tokens=clip.tokenize(formatted,skip_template=True)
    pairs=tokens["qwen4"][0]
    if strip_mode=="krea2_user":
        marker="<|im_start|>user\n"
        pos=formatted.find(marker)
        if pos<0:
            raise ValueError("Krea2 donor prompt is missing its user-turn prefix")
        prefix=formatted[:pos+len(marker)]
        backend=clip.tokenizer.backend
        prefix_ids=backend.encode(prefix,add_special_tokens=False)
        ids=[int(p[0]) for p in pairs]
        if ids[:len(prefix_ids)]!=prefix_ids:
            # If a token spans the boundary, preserve it as the first
            # content token; derive the cut from the same full tokenization.
            encoded=backend(formatted,add_special_tokens=False,return_offsets_mapping=True)
            if list(encoded["input_ids"])!=ids:
                raise ValueError("Qwen4 tokenizer offset mapping disagrees with token IDs")
            cut=next((i for i,(_,end) in enumerate(encoded["offset_mapping"])
                      if end>len(prefix)),len(ids))
        else:
            cut=len(prefix_ids)
        if cut>=len(ids):
            raise ValueError("Krea2 donor prompt contains no post-prefix tokens")
        tokens[CUT]=cut
    elif strip_mode:
        raise ValueError("Unsupported native Qwen4 prefix mode")
    return tokens


def source_ids(clip,formatted,strip_mode,max_length):
    tokens=raw_tokens(clip,formatted,strip_mode)
    ids=[int(p[0]) for p in tokens["qwen4"][0][:max_length]]
    cut=int(tokens.get(CUT,0))
    if cut>=len(ids):
        raise ValueError("Calibration max length truncates the complete Qwen4 prompt prefix")
    return ids,cut


def pack_ids(ids):
    return {"qwen4":[[(int(i),1.0) for i in ids]]}


@torch.no_grad()
def encode_batches(clip,full_ids,cuts,selected,*,layer_spec,batch_size,cache_dir,tag):
    # Qwen4 native forward accepts a single unpadded prompt. Batch size
    # groups scratch writes only; model stays admitted for the entire pass.
    order=sorted(range(len(full_ids)),key=lambda i:len(full_ids[i]))
    if not order:
        raise ValueError("No Qwen4 calibration prompts")
    n_taps=1 if layer_spec=="last" else len(layer_spec)
    hidden=None
    with clip.pk_hidden_state_session(pack_ids(full_ids[order[-1]])) as extract:
        for start in range(0,len(order),batch_size):
            chunk={}
            for i in order[start:start+batch_size]:
                if not selected[i]:
                    continue
                states=extract(pack_ids(full_ids[i]),layer_spec)
                if states.ndim!=4 or states.shape[:3]!=(1,n_taps,len(full_ids[i])):
                    raise ValueError("Unexpected Qwen4 PK hidden-state geometry")
                hidden=int(states.shape[-1])
                idx=torch.tensor([cuts[i]+s for s in selected[i]],dtype=torch.long)
                # Preserve the BF16 donor tap values exactly, rather than
                # introducing FP16 clipping/rounding of native BF16 states.
                chunk[i]=states[0].index_select(1,idx).to(dtype=torch.bfloat16).contiguous()
            torch.save(chunk,cache_dir/f"{tag}_{start:06d}.pt")
            done=min(start+batch_size,len(order))
            if done==len(order) or (start//batch_size+1)%25==0:
                print(f"  [{tag}] {done}/{len(order)} prompts",flush=True)
    if hidden is None:
        raise ValueError("No Qwen4 calibration hidden states extracted")
    return n_taps,hidden


def validate_key(clip,key):
    from .registry import resolve_target
    info=clip.pk_source_info()
    if key.meta.target_preset not in PRESETS or key.meta.source_contract!=CONTRACT:
        raise ValueError("Use a Krea2 or MOSS key calibrated with this native Qwen4 feature contract")
    if info.get("contract")!=CONTRACT or key.meta.source_layer_norm:
        raise ValueError("Qwen4 PK hidden-state contract mismatch")
    resolve_target(key,key.meta.target_preset)
    signature=key.meta.source_checkpoint_signature
    path=info.get("checkpoint_path")
    if signature and (not path or checkpoint_signature(path)!=signature):
        raise ValueError("Qwen4 PK key was calibrated on a different checkpoint/quantization")
    if key.d_source!=info["hidden_size"]:
        raise ValueError("Qwen4 PK donor width mismatch")


def patch_native(clip,key,*,contrast=1.,scale_multiplier=1.,norm_match="off",
                 honor_key_template=True,honor_key_layer=True,transform_pooled=True):
    from .encode import format_prompt_for_key,parse_source_layer
    from .apply import apply_conditioning
    if not honor_key_template or not honor_key_layer:
        raise ValueError("Native Qwen4 PK requires the calibrated template and layers")
    validate_key(clip,key)
    patched=clip.clone()
    orig_clone=patched.clone
    # raw_tokens must call the original native tokenization, not this wrapper.
    original=clip
    layers=parse_source_layer(key.meta.source_layer)
    if layers is None:
        raise ValueError("Missing Qwen4 PK layer specification")

    def tokenize(self,text,*args,**kwargs):
        for name in ("images","image","videos","video","audio","audios","minimax_ref_items"):
            value=kwargs.get(name)
            if value is not None and (not isinstance(value,(list,tuple)) or len(value)):
                raise ValueError("Native Qwen4 Krea2/MOSS PK supports text-only conditioning")
        formatted=format_prompt_for_key(text,key)
        return raw_tokens(original,formatted,key.meta.strip_prefix_mode)

    def encode(self,tokens,return_pooled=False,return_dict=False,**kwargs):
        if self.patcher.forced_hooks is not None and self.use_clip_schedule:
            raise ValueError("Native Qwen4 PK does not support scheduled CLIP hooks")
        with torch.no_grad():
            x=self.pk_hidden_states(tokens,layers)
            x=x[:,:,int(tokens.get(CUT,0)):,:]
            if x.shape[1]==1:
                x=x[:,0]
            mapped=apply_conditioning([[x,{"pooled_output":None}]],key,
                                      contrast=contrast,scale_multiplier=scale_multiplier,
                                      norm_match=norm_match,transform_pooled=transform_pooled)[0]
        cond,meta=mapped
        if return_dict:
            return {"cond":cond,**meta}
        return (cond,meta.get("pooled_output")) if return_pooled else cond

    def scheduled(self,tokens,unprojected=False,add_dict=None,show_pbar=True):
        result=encode(self,tokens,return_dict=True)
        cond=result.pop("cond")
        result.update(add_dict or {})
        if hasattr(self,"add_hooks_to_dict"):
            self.add_hooks_to_dict(result)
        return [[cond,result]]

    def clone(self,*args,**kwargs):
        return patch_native(orig_clone(*args,**kwargs),key,contrast=contrast,
                            scale_multiplier=scale_multiplier,norm_match=norm_match,
                            honor_key_template=honor_key_template,honor_key_layer=honor_key_layer,
                            transform_pooled=transform_pooled)

    def reject_generate(self,*args,**kwargs):
        raise ValueError("Use the unpatched Qwen4 CLIP for LLM generation")

    patched._pk_calibrator_patched=True
    patched.tokenize=types.MethodType(tokenize,patched)
    patched.encode_from_tokens=types.MethodType(encode,patched)
    patched.encode_from_tokens_scheduled=types.MethodType(scheduled,patched)
    patched.clone=types.MethodType(clone,patched)
    patched.generate=types.MethodType(reject_generate,patched)
    return patched
