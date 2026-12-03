"""FLUX.3 text-only conditioning contract shared by fit and inference."""
import numbers

LAYERS=(4,8,12,16,20,24,28,32)
DIM=2560
MULTIPLE=80
TEMPLATE="<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
TARGET_DEPTH=36


def pad_id(clip):
    stage=clip.cond_stage_model
    name=getattr(stage,"clip",None)
    inner=getattr(stage,name,None) if isinstance(name,str) else stage
    value=getattr(inner,"special_tokens",{}).get("pad")
    if not isinstance(value,numbers.Integral) or not getattr(inner,"enable_attention_masks",False):
        raise ValueError("FLUX.3 requires a native pad token and attention masks.")
    return int(value)


def validate_source(clip):
    from comfy.sd1_clip import SD1ClipModel
    stage=clip.cond_stage_model
    if not isinstance(stage,SD1ClipModel) or type(stage).encode_token_weights is not SD1ClipModel.encode_token_weights:
        raise ValueError("FLUX.3 source: load a plain single-stream Qwen encoder (e.g. qwen_image), not a diffusion-specific conditioning wrapper.")
    pad=pad_id(clip)
    tokenizer=clip.tokenizer
    inner=getattr(tokenizer,getattr(tokenizer,"clip",""),None)
    hf=getattr(inner,"tokenizer",None)
    if hf is None or not hasattr(hf,"get_vocab"):
        raise ValueError("FLUX.3 requires a native Qwen tokenizer.")
    vocab=hf.get_vocab()
    if vocab.get("<|endoftext|>")!=pad or "<|im_start|>" not in vocab or "<|im_end|>" not in vocab:
        raise ValueError("FLUX.3 currently supports Qwen-family text-only encoders with matching native special tokens.")


def pad_count(ids,pad):
    n=0
    for token in reversed(ids):
        if token!=pad:
            break
        n+=1
    return n


def pad_tokens(tokens,pad,max_length=None):
    """Return a fresh single-stream token dictionary with native right padding."""
    if not isinstance(tokens,dict) or len(tokens)!=1:
        raise ValueError("FLUX.3 requires a single text token stream.")
    key,batches=next(iter(tokens.items()))
    if len(batches)!=1 or not batches[0]:
        raise ValueError("FLUX.3 requires one nonempty text sequence.")
    pairs=list(batches[0])
    if any(len(p) not in (2,3) or not isinstance(p[0],numbers.Integral) or p[1]!=1.0 for p in pairs):
        raise ValueError("FLUX.3 text keys do not support weighted tokens, textual inversions or image/video embeddings.")
    ids=[int(p[0]) for p in pairs]
    content=len(ids)-pad_count(ids,pad)
    if not content or pad in ids[:content]:
        raise ValueError("Unexpected padding inside FLUX.3 prompt.")
    if max_length is not None and content>max_length:
        raise ValueError(f"FLUX.3 prompt has {content} tokens before padding; increase max length above {max_length}, or use shorter prompts.")
    pairs=pairs[:content]
    entry=(pad,1.0,0) if len(pairs[0])==3 else (pad,1.0)
    pairs.extend([entry]*(-content%MULTIPLE))
    return {key:[pairs]}


def alignment_with_padding(src_ids,tgt_ids,src_pad,tgt_pad,align_body):
    """Align actual text separately, then sample up to eight corresponding pad states.

    Native target padding is attended by the DiT. Cap samples to avoid
    overwhelming short-prompt text regression with repeated padding states.
    """
    ns=pad_count(src_ids,src_pad)
    nt=pad_count(tgt_ids,tgt_pad)
    a=len(src_ids)-ns
    b=len(tgt_ids)-nt
    si,ti,cm=align_body(src_ids[:a],tgt_ids[:b])
    si,ti,cm=list(si),list(ti),list(cm)
    k=min(ns,nt,8)
    for j in range(k):
        si.append(a+round(j*(ns-1)/max(k-1,1)))
        ti.append(b+round(j*(nt-1)/max(k-1,1)))
        cm.append(False)
    return si,ti,cm
