"""Anima native pre-adapter conditioning contract (text only)."""
import numbers
import math

DIM = 1024
T5_STREAM = "t5xxl"
QWEN_STREAM = "qwen3_06b"
T5_VOCAB = 32128


def validate_source(clip):
    from comfy.sd1_clip import SD1ClipModel
    stage = clip.cond_stage_model
    if not isinstance(stage, SD1ClipModel) or type(stage).encode_token_weights is not SD1ClipModel.encode_token_weights:
        raise ValueError("Anima requires a plain single-stream source encoder (e.g. Qwen3.5 with qwen_image).")
    name = getattr(stage, "clip", None)
    inner = getattr(clip.tokenizer, name, None) if isinstance(name, str) else None
    hf = getattr(inner, "tokenizer", None)
    if hf is None or not hasattr(hf, "get_vocab") or "<|im_start|>" not in hf.get_vocab():
        raise ValueError("Anima currently requires a plain Qwen-family source tokenizer.")
    return name, inner


def validate_target(clip):
    from comfy.text_encoders.anima import AnimaTEModel, AnimaTokenizer
    if not isinstance(clip.cond_stage_model, AnimaTEModel) or not isinstance(clip.tokenizer, AnimaTokenizer):
        raise ValueError("Anima target must be the native Qwen3-0.6B Anima text encoder.")


def _pairs(batches, label):
    if len(batches) != 1 or not batches[0]:
        raise ValueError(f"Anima requires one nonempty {label} token sequence.")
    pairs = list(batches[0])
    if any(len(p) not in (2, 3) or not isinstance(p[0], numbers.Integral)
           or not isinstance(p[1], numbers.Real) or not math.isfinite(p[1]) for p in pairs):
        raise ValueError("Anima text-only keys do not support textual inversion or multimodal embeddings.")
    return pairs


def source_tokens(clip, text, return_word_ids=False, **kwargs):
    name, inner = validate_source(clip)
    if any(kwargs.get(k) is not None and (not isinstance(kwargs[k], (list, tuple)) or len(kwargs[k]))
           for k in ("image", "images", "video", "videos")):
        raise ValueError("Anima Plato keys support text only.")
    if "embedding:" in text.lower():
        raise ValueError("Anima Plato keys do not support textual inversion.")
    # Bypass the source's diffusion/chat wrapper. Native Anima parses weights
    # but applies them only on the T5 side, not on the Qwen hidden states.
    pairs = _pairs(inner.tokenize_with_weights(text, return_word_ids, **kwargs), "source")
    return {name: [[(p[0], 1.0, *p[2:]) for p in pairs]]}


def tokenize(clip, t5, text, return_word_ids=False, **kwargs):
    out = source_tokens(clip, text, return_word_ids, **kwargs)
    pairs = _pairs(t5.tokenize_with_weights(text, return_word_ids, **kwargs), "T5")
    if any(not 0 <= p[0] < T5_VOCAB for p in pairs):
        raise ValueError("Anima T5 token ID is out of range.")
    out[T5_STREAM] = [pairs]
    return out


def split_tokens(tokens):
    import torch
    if not isinstance(tokens, dict) or T5_STREAM not in tokens or len(tokens) != 2:
        raise ValueError("Anima requires source and T5 token streams from the patched CLIP.")
    pairs = _pairs(tokens[T5_STREAM], "T5")
    if any(not 0 <= p[0] < T5_VOCAB for p in pairs):
        raise ValueError("Anima T5 token ID is out of range.")
    source = {k: v for k, v in tokens.items() if k != T5_STREAM}
    raw = _pairs(next(iter(source.values())), "source")
    if any(p[1] != 1.0 for p in raw):
        raise ValueError("Anima Qwen source token weights must be 1.0.")
    return source, {"t5xxl_ids": torch.tensor([p[0] for p in pairs], dtype=torch.int),
                    "t5xxl_weights": torch.tensor([p[1] for p in pairs], dtype=torch.float32)}


def attach(conditioning, metadata):
    return [[tensor, {**(meta or {}), **metadata}] for tensor, meta in conditioning]


def finalize(mapped, meta):
    import torch
    ids, weights = meta.get("t5xxl_ids"), meta.get("t5xxl_weights")
    if mapped.ndim != 3 or mapped.shape[0] != 1 or mapped.shape[-1] != DIM:
        raise ValueError("Anima requires [1, Qwen sequence, 1024] pre-adapter conditioning.")
    if (not torch.is_tensor(ids) or not torch.is_tensor(weights) or ids.ndim != 1
        or weights.shape != ids.shape or ids.numel() == 0 or ids.dtype not in (torch.int32, torch.int64)
        or not weights.is_floating_point() or not bool(torch.isfinite(weights).all())
        or int(ids.min()) < 0 or int(ids.max()) >= T5_VOCAB):
        raise ValueError("Anima requires native T5 IDs and weights; use Patch CLIP or Plato Key Encode.")
    # Anima's model-side adapter uses T5 metadata, not the source's pooling or mask.
    meta.pop("attention_mask", None)
    meta["pooled_output"] = None
