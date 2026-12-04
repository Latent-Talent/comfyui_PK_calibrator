"""Experimental MiniMax H3 video text-only conditioning contract."""
import numbers

DIM = 5120
DEPTH = 50
TARGET_STREAM = "qwen3vl_32b"
SOURCE_LAYER = -1  # final block before the source's optional final norm
PRESET = "minimax_h3"
VISION_MARKERS = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")
REFERENCE_ARGS = ("image", "images", "video", "videos", "audio", "audios",
                  "minimax_ref_items", "reference_images", "reference_videos", "refs")


def special_id(hf, marker):
    value = hf.convert_tokens_to_ids(marker)
    if isinstance(value, numbers.Integral) and hf.convert_ids_to_tokens(int(value)) == marker:
        return int(value)
    return None


def identical_tokens(src_hf, tgt_hf, src_ids, tgt_ids):
    # Equal numeric IDs are insufficient when special-token vocabularies differ.
    return (len(src_ids) == len(tgt_ids)
            and src_hf.convert_ids_to_tokens(src_ids) == tgt_hf.convert_ids_to_tokens(tgt_ids))


def validate_source(clip):
    from comfy.sd1_clip import SD1ClipModel
    stage = clip.cond_stage_model
    if not isinstance(stage, SD1ClipModel) or type(stage).encode_token_weights is not SD1ClipModel.encode_token_weights:
        raise ValueError("H3 requires a plain single-stream Qwen encoder, not a diffusion-specific conditioning wrapper.")
    name = getattr(stage, "clip", None)
    inner = getattr(clip.tokenizer, name, None) if isinstance(name, str) else None
    hf = getattr(inner, "tokenizer", None)
    if hf is None or special_id(hf, "<|im_start|>") is None:
        raise ValueError("H3 requires a native Qwen-family tokenizer.")
    if getattr(inner, "start_token", None) is not None or getattr(inner, "end_token", None) is not None:
        raise ValueError("H3 requires a plain Qwen tokenizer without automatic start/end tokens.")
    return name, inner


def validate_target(clip):
    from comfy.text_encoders.minimax import MiniMaxH3TEModel, MiniMaxH3Tokenizer
    stage = clip.cond_stage_model
    if not isinstance(stage, MiniMaxH3TEModel) or not isinstance(clip.tokenizer, MiniMaxH3Tokenizer):
        raise ValueError("Use the native H3 video Qwen3-VL-32B encoder, not p-H3-Image or another MiniMax model.")
    inner = getattr(stage, TARGET_STREAM, None)
    model = getattr(getattr(inner, "transformer", None), "model", None)
    if inner is None or inner.num_layers != DEPTH or model is None or getattr(model, "norm", None) is not None:
        raise ValueError("H3 target must have 50 layers and no final normalization.")
    if getattr(inner, "enable_attention_masks", True):
        raise ValueError("Unexpected H3 target attention mask configuration.")


def reject_references(text, kwargs):
    if not isinstance(text, str):
        raise ValueError("H3 text-only keys require a string prompt.")
    for key in REFERENCE_ARGS:
        value = kwargs.get(key)
        if value is not None and not (isinstance(value, (tuple, list, dict)) and len(value) == 0):
            raise ValueError("H3 experimental keys do not support image, audio or video references.")
    if "embedding:" in text.lower() or any(mark in text for mark in VISION_MARKERS):
        raise ValueError("H3 experimental keys do not support textual inversion or vision tokens.")


def validate_tokens(tokens, stream=None):
    if not isinstance(tokens, dict) or len(tokens) != 1:
        raise ValueError("H3 requires a single raw text token stream.")
    name, batches = next(iter(tokens.items()))
    if stream is not None and name != stream:
        raise ValueError("Unexpected H3 token stream.")
    if not isinstance(batches, (tuple, list)) or len(batches) != 1 or not batches[0]:
        raise ValueError("H3 requires one nonempty token sequence.")
    pairs = batches[0]
    for p in pairs:
        if (not isinstance(p, (tuple, list)) or len(p) not in (2, 3)
                or not isinstance(p[0], numbers.Integral) or p[0] < 0 or p[1] != 1.0):
            raise ValueError("H3 text-only keys require integer token IDs and unit weights.")
    return pairs


def source_tokens(clip, text, return_word_ids=False, **kwargs):
    reject_references(text, kwargs)
    name, inner = validate_source(clip)
    # Bypass the diffusion/chat wrapper, matching H3's raw prompt presentation.
    # Do not allow caller-specific padding or weighting to alter calibration.
    batches = inner.tokenize_with_weights(text, return_word_ids=return_word_ids,
                                           disable_weights=True, min_length=1)
    tokens = {name: batches}
    pairs = validate_tokens(tokens, name)
    if text == "" and (len(pairs) != 1 or pairs[0][0] != inner.pad_token):
        raise ValueError("H3 source empty prompt must resolve to exactly its native pad token.")
    forbidden = {special_id(inner.tokenizer, m) for m in VISION_MARKERS}
    if any(p[0] in forbidden for p in pairs):
        raise ValueError("H3 text-only keys do not support vision tokens.")
    return tokens


def target_tokens(clip, text):
    reject_references(text, {})
    tokens = clip.tokenize(text)
    pairs = validate_tokens(tokens, TARGET_STREAM)
    if text == "" and (len(pairs) != 1 or pairs[0][0] != 151643):
        raise ValueError("Native H3 empty prompt must resolve to token 151643.")
    return tokens


def token_count(clip, tokens):
    name, inner = validate_source(clip)
    pairs = validate_tokens(tokens, name)
    forbidden = {special_id(inner.tokenizer, m) for m in VISION_MARKERS}
    if any(p[0] in forbidden for p in pairs):
        raise ValueError("H3 text-only keys do not support vision tokens.")
    return len(pairs)


def finalize(mapped, meta, text_length):
    import torch
    if text_length is None:
        raise ValueError("H3 requires the calibrated Patch CLIP or Plato Key Encode node; bare Apply cannot verify text-only inputs.")
    if mapped.ndim != 3 or mapped.shape[0] != 1 or mapped.shape[1] != text_length or mapped.shape[-1] != DIM:
        raise ValueError("H3 requires [1, raw text sequence, 5120] conditioning.")
    if not bool(torch.isfinite(mapped).all()):
        raise ValueError("Nonfinite H3 conditioning.")
    meta.pop("attention_mask", None)
    meta["pooled_output"] = None
    # Native tag 1 = text; tag 0 = vision, which is unsupported here.
    meta["minimax_token_tags"] = torch.ones(text_length, dtype=torch.long, device="cpu")


def alignment(src_hf, tgt_hf, src_ids, tgt_ids, align_tokens, *, empty=False):
    """Only match text when both tokenizers decode the same complete string."""
    if empty:
        if len(src_ids) != 1 or len(tgt_ids) != 1:
            raise ValueError("H3 empty prompt must contain one token in both encoders.")
        return [0], [0], [False]
    def decode(hf, ids):
        return hf.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decode(src_hf, src_ids) != decode(tgt_hf, tgt_ids):
        raise ValueError("H3 source and target tokenizers decoded different prompt text.")
    if identical_tokens(src_hf, tgt_hf, src_ids, tgt_ids):
        indices = list(range(len(src_ids)))
        return indices, indices.copy(), [True] * len(indices)
    si, ti, flags = align_tokens(src_ids, tgt_ids, src_hf, tgt_hf,
                                 suffix_tokens=0, same_tokenizer=False)
    valid = [(s, t, f) for s, t, f in zip(si, ti, flags)
             if decode(src_hf, src_ids[:s+1]) == decode(tgt_hf, tgt_ids[:t+1])]
    if not valid:
        raise ValueError("H3 prompt has no matching decoded token prefixes.")
    return tuple(map(list, zip(*valid)))


def check_native_conditioning(conditioning, text_length, *, target=False):
    """Validate public CLIP output before fitting or measuring a key."""
    import torch
    if len(conditioning) != 1:
        raise ValueError("H3 calibration requires one unscheduled conditioning entry.")
    tensor, meta = conditioning[0]
    if tensor.ndim != 3 or tensor.shape[:2] != (1, text_length) or not bool(torch.isfinite(tensor).all()):
        raise ValueError("H3 encoder returned nonfinite or incorrectly shaped conditioning.")
    if target:
        if tensor.shape[-1] != DIM:
            raise ValueError("H3 native target conditioning must have 5120 features.")
        tags = meta.get("minimax_token_tags")
        if (not torch.is_tensor(tags) or tags.dtype != torch.long or tags.shape != (text_length,)
                or not bool((tags == 1).all())):
            raise ValueError("Native H3 conditioning must have one text modality tag per token.")
        if meta.get("attention_mask") is not None:
            raise ValueError("Native H3 unexpectedly supplied an attention mask.")
    return tensor


def raw_source_conditioning(clip, tokens):
    """The same extraction settings as the patched CLIP path, without projection."""
    from .encode import _override_clip_extraction
    n = token_count(clip, tokens)
    previous = clip.layer_idx
    try:
        clip.clip_layer(SOURCE_LAYER)
        with _override_clip_extraction(clip.cond_stage_model, SOURCE_LAYER, False):
            cond = clip.encode_from_tokens_scheduled(tokens)
        return check_native_conditioning(cond, n)
    finally:
        clip.clip_layer(previous)


def is_empty_tokens(clip, tokens):
    name, inner = validate_source(clip)
    pairs = validate_tokens(tokens, name)
    return len(pairs) == 1 and pairs[0][0] == inner.pad_token


def content_alignment(si, ti, flags):
    """First-token states are not part of the ordinary linear regression."""
    return [(s, t, f) for s, t, f in zip(si, ti, flags) if s > 0 and t > 0 and f]


def measure_sink(train, heldout):
    """Estimate the native first-token vector from training prompts only."""
    import torch
    if not train or not heldout:
        raise ValueError("H3 sink estimation needs both training and validation prompts.")
    x = torch.stack(train).double()
    y = torch.stack(heldout).double()
    sink = x.mean(0)
    def stats(values):
        cos = torch.nn.functional.cosine_similarity(values, sink.expand_as(values), dim=-1)
        error = (values - sink).norm(dim=-1) / values.norm(dim=-1).clamp_min(1e-12)
        return float(cos.min()), float(error.max())
    tc, te = stats(x)
    vc, ve = stats(y)
    # Refuse to substitute a constant if the selected native target does not
    # actually exhibit the empirically documented stable first-token sink.
    if min(tc, vc) < 0.99 or max(te, ve) > 0.15:
        raise ValueError(f"H3 native token-0 is not sufficiently stable: train cosine={tc:.5f}, validation cosine={vc:.5f}, max relative error={max(te,ve):.5f}.")
    return sink.float(), {"sink_train_min_cosine":tc,"sink_validation_min_cosine":vc,
                          "sink_train_max_rel_l2":te,"sink_validation_max_rel_l2":ve}


def require_anchors(key):
    import torch
    for name in ("h3_sink", "h3_empty"):
        value = getattr(key, name, None)
        if not torch.is_tensor(value) or value.shape != (DIM,) or not bool(torch.isfinite(value).all()):
            raise ValueError("H3 key lacks measured sink/empty conditioning. Recalibrate with the current h3-test branch.")
    if key.weight.ndim != 2 or key.target_prefix is not None or key.target_suffix is not None:
        raise ValueError("H3 requires a single projection without additional prefix/suffix tensors.")


def project_text(tensor, key, meta, length, empty, project, **kwargs):
    """Preserve native attention sink; project only ordinary content tokens."""
    import torch
    require_anchors(key)
    if tensor.ndim != 3 or tensor.shape != (1, length, key.d_source) or length < 1:
        raise ValueError("Unexpected H3 source conditioning shape.")
    if empty and length != 1:
        raise ValueError("H3 empty conditioning must contain exactly one token.")
    anchor = key.h3_empty if empty else key.h3_sink
    head = anchor.to(device=tensor.device, dtype=torch.float32).view(1,1,DIM)
    if length == 1:
        mapped = head
    else:
        body = project(tensor[:,1:,:].float(), key.weight, key.mu_x, key.mu_y, **kwargs)
        mapped = torch.cat((head, body.float()), dim=1)
    finalize(mapped, meta, length)
    return mapped
