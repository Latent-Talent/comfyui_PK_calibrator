"""Native MiniMax H3 video text-only diagnostic. Run from a stopped ComfyUI installation."""
import argparse
import gc
import json
import math
import sys
from pathlib import Path

DEFAULT_PROMPTS = [
    "A woman walks along a rainy city street. The camera slowly tracks behind her.",
    'A close-up of a man speaking: "Wait here." Traffic and footsteps are audible.',
    "A red balloon rises over a field as the camera tilts upward.",
    "夜晚的城市，镜头缓慢推进，远处传来雨声。",
    "A child opens a wooden box, pauses, then smiles. A soft musical chord plays.",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--source-clip-type", default="qwen_image")
    parser.add_argument("--key")
    parser.add_argument("--prompts-file")
    parser.add_argument("--output", default="h3_diagnostics.json")
    args = parser.parse_args(argv)
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, str(Path(args.comfy).resolve()))
    import torch
    from pk_calibration import minimax_h3 as h3
    from pk_calibration.engine import _load_comfy_clip, _unload_comfy_clip, _get_hf_tokenizer, align_token_sequences
    from pk_calibration.encode import patch_clip_with_key
    from pk_calibration.format import load_key
    from pk_calibration.registry import resolve_target

    prompts = DEFAULT_PROMPTS if not args.prompts_file else [
        line for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        parser.error("Provide at least one nonempty held-out prompt.")
    prompts = ["", *prompts]
    key = load_key(args.key) if args.key else None
    if key is not None:
        resolve_target(key, "minimax_h3")
    report = {"source": str(Path(args.source)), "target": str(Path(args.target)),
              "key": args.key, "rows": []}
    source_rows = []
    def cpu(tensor):
        return tensor.detach().to("cpu", torch.float32).clone()
    def metrics(a, b):
        a, b = a.float(), b.float()
        return {"cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()),
                "relative_l2": float((a-b).norm() / b.norm().clamp_min(1e-12)),
                "rms_ratio": float(a.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12))}
    with torch.no_grad():
        src = _load_comfy_clip(args.source, args.source_clip_type)
        patched = None
        try:
            h3.validate_source(src)
            src_hf = _get_hf_tokenizer(src)
            patched = patch_clip_with_key(src, key) if key is not None else None
            for prompt in prompts:
                tokens = h3.source_tokens(src, prompt)
                ids = [int(p[0]) for p in h3.validate_tokens(tokens)]
                raw = cpu(h3.raw_source_conditioning(src, tokens))
                mapped = None
                parity = None
                if patched is not None:
                    ptokens = patched.tokenize(prompt)
                    if tokens != ptokens:
                        raise ValueError("Patched and calibration token streams differ.")
                    cond = patched.encode_from_tokens_scheduled(ptokens)
                    mapped = cpu(h3.check_native_conditioning(cond, len(ids), target=True))
                    direct = patched.encode_from_tokens(ptokens, return_dict=True)
                    direct_tensor = direct.pop("cond")
                    direct_mapped = cpu(h3.check_native_conditioning([[direct_tensor, direct]], len(ids), target=True))
                    parity = metrics(mapped, direct_mapped)
                    if parity["relative_l2"] > 0.005:
                        raise ValueError(f"Patched scheduled/dictionary parity failed: {parity}")
                source_rows.append((ids, tuple(raw.shape), mapped, parity))
                print(f"[H3 diagnostic] source {len(source_rows)}/{len(prompts)}", flush=True)
        finally:
            del patched
            _unload_comfy_clip(src)
            del src
            gc.collect()
        tgt = _load_comfy_clip(args.target, "minimax")
        try:
            h3.validate_target(tgt)
            tgt_hf = _get_hf_tokenizer(tgt)
            for i, (prompt, (ids, src_shape, mapped, parity)) in enumerate(zip(prompts, source_rows)):
                tokens = h3.target_tokens(tgt, prompt)
                target_ids = [int(p[0]) for p in h3.validate_tokens(tokens)]
                target = cpu(h3.check_native_conditioning(tgt.encode_from_tokens_scheduled(tokens), len(target_ids), target=True))
                si, ti, _ = h3.alignment(src_hf, tgt_hf, ids, target_ids, align_token_sequences, empty=not prompt)
                row = {"index": i, "prompt": prompt, "source_shape": src_shape, "target_shape": list(target.shape),
                       "aligned_tokens": len(si), "source_coverage": len(si)/len(ids),
                       "target_coverage": len(ti)/len(target_ids), "native_tags_valid": True}
                if mapped is not None:
                    row["mapped_shape"] = list(mapped.shape)
                    row["scheduled_dictionary_parity"] = parity
                    row["mapped_vs_native"] = metrics(mapped[0, si], target[0, ti])
                    row["native_first_token"] = metrics(mapped[0,:1], target[0,:1])
                    content = h3.content_alignment(si,ti,[True]*len(si)) if prompt else []
                    if content:
                        row["content_only"] = metrics(mapped[0,[r[0] for r in content]],target[0,[r[1] for r in content]])
                report["rows"].append(row)
                print(f"[H3 diagnostic] target {i+1}/{len(prompts)}: " + json.dumps({k:v for k,v in row.items() if k!="prompt"}, allow_nan=False), flush=True)
        finally:
            _unload_comfy_clip(tgt)
            del tgt
            gc.collect()
    if key is not None:
        ordinary = [r["mapped_vs_native"] for r in report["rows"] if r["prompt"]]
        report["mean_prompt_metrics"] = {name: sum(row[name] for row in ordinary)/len(ordinary) for name in ordinary[0]}
        content = [r["content_only"] for r in report["rows"] if "content_only" in r]
        if content:
            report["mean_content_metrics"] = {name:sum(row[name] for row in content)/len(content) for name in content[0]}
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print("Report: " + args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
