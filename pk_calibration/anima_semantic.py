"""Experimental Anima semantic teacher diagnostics. No diffusion-weight changes."""
from pathlib import Path
import torch
import torch.nn.functional as F
from . import anima


def native_parts(conditioning):
    if len(conditioning)!=1:
        raise ValueError("Anima experiment requires one unscheduled conditioning entry.")
    states,meta=conditioning[0]
    meta=dict(meta)
    anima.finalize(states,meta)
    if not states.is_floating_point() or not bool(torch.isfinite(states).all()):
        raise ValueError("Invalid native Anima hidden states.")
    return states,meta["t5xxl_ids"],meta["t5xxl_weights"]


def shared_queries(original,enhanced):
    """Teacher Qwen context + student's original T5 IDs/weights; no token alignment."""
    _,ids,weights=native_parts(original)
    states,_,_=native_parts(enhanced)
    # Keep no enhanced prompt mask or scheduling metadata: the native Anima
    # adapter uses Qwen states plus original T5 query IDs and weights.
    return [[states,dict(t5xxl_ids=ids.clone(),t5xxl_weights=weights.clone(),pooled_output=None)]]


def native_variants(clip,original,enhanced):
    anima.validate_target(clip)
    if not isinstance(original,str) or not isinstance(enhanced,str):
        raise ValueError("Provide original and enhanced prompt text.")
    def encode(text):
        if "embedding:" in text.lower():
            raise ValueError("Textual inversion is not supported in the semantic experiment.")
        tokens=clip.tokenize(text)
        anima._pairs(tokens[anima.QWEN_STREAM],"native Qwen")
        anima._pairs(tokens[anima.T5_STREAM],"native T5")
        from .encode import _override_clip_extraction
        work=clip.clone()
        work.clip_layer(None)
        with _override_clip_extraction(work.cond_stage_model,"last",False):
            cond=work.encode_from_tokens_scheduled(tokens)
        native_parts(cond)
        return cond
    a,b=encode(original),encode(enhanced)
    return a,b,shared_queries(a,b)


def adapter_prefix(keys):
    suffix="llm_adapter.embed.weight"
    prefixes=[k[:-len("embed.weight")] for k in keys if k.endswith(suffix)
              and (k==suffix or k[-len(suffix)-1]==".")]
    if len(prefixes)!=1:
        raise ValueError("Expected exactly one native Anima llm_adapter in the checkpoint.")
    return prefixes[0]


def load_adapter(checkpoint,device="cpu",dtype=torch.float32):
    """Read ONLY native adapter tensors from a local unquantized safetensors file."""
    from safetensors import safe_open
    from comfy.ldm.anima.model import LLMAdapter
    from comfy.ops import disable_weight_init
    if Path(checkpoint).suffix.lower()!=".safetensors":
        raise ValueError("Use an Anima BF16/FP16/FP32 safetensors checkpoint.")
    model=LLMAdapter(device="cpu",dtype=dtype,operations=disable_weight_init)
    expected=model.state_dict()
    with safe_open(str(checkpoint),framework="pt",device="cpu") as f:
        prefix=adapter_prefix(f.keys())
        found={k[len(prefix):] for k in f.keys() if k.startswith(prefix)}
        if found!=set(expected):
            missing=sorted(set(expected)-found)
            extra=sorted(found-set(expected))
            raise ValueError(f"Unsupported adapter layout: missing={missing[:5]}, extra={extra[:5]}. Use a native, unquantized Anima checkpoint.")
        state={}
        for name,target in expected.items():
            tensor=f.get_tensor(prefix+name)
            if tensor.dtype not in (torch.float16,torch.bfloat16,torch.float32) or tensor.shape!=target.shape:
                raise ValueError("Unsupported adapter tensor: "+name)
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("Nonfinite adapter tensor: "+name)
            state[name]=tensor
        model.load_state_dict(state,strict=True)
    return model.to(device=device).eval().requires_grad_(False)


def adapted(adapter,states,ids,weights,pad=True):
    """Match native preprocess_text_embeds including T5 weights and zero padding.
    Remains differentiable with respect to states for later residual training.
    """
    p=next(adapter.parameters())
    if states.ndim!=3 or states.shape[0]!=1 or states.shape[-1]!=anima.DIM:
        raise ValueError("Expected [1, Qwen sequence, 1024].")
    if ids.ndim!=1 or ids.shape!=weights.shape or not ids.numel():
        raise ValueError("Expected one nonempty T5 ID/weight sequence.")
    if ids.dtype not in (torch.int32,torch.int64) or int(ids.min())<0 or int(ids.max())>=anima.T5_VOCAB:
        raise ValueError("Invalid T5 token IDs.")
    if not weights.is_floating_point() or not bool(torch.isfinite(weights).all()):
        raise ValueError("Invalid T5 weights.")
    out=adapter(states.to(device=p.device,dtype=p.dtype),ids.to(device=p.device,dtype=torch.long)[None])
    out=out*weights.to(out)[None,:,None]
    if pad and out.shape[1]<512:
        out=F.pad(out,(0,0,0,512-out.shape[1]))
    return out


def aligned_metrics(a,b):
    """Only call on the same T5 query sequence, without zero padding."""
    if a.shape!=b.shape:
        raise ValueError("Token metrics require matching query positions.")
    a,b=a.float(),b.float()
    return dict(cosine=float(F.cosine_similarity(a,b,dim=-1).mean()),
                relative_l2=float((a-b).norm()/b.norm().clamp_min(1e-8)),
                rms_a=float(a.square().mean().sqrt()),rms_b=float(b.square().mean().sqrt()))
