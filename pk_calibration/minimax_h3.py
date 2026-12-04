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
    forbidden = {special_id(inner.tokenizer, m) for m in VISION_MARKERS}
    if any(p[0] in forbidden for p in pairs):
        raise ValueError("H3 text-only keys do not support vision tokens.")
    return tokens


def target_tokens(clip, text):
    reject_references(text, {})
    tokens = clip.tokenize(text)
    validate_tokens(tokens, TARGET_STREAM)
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
