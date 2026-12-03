"""Opt-in prompt mixing launcher; local calibration engine."""
from __future__ import annotations

import argparse
import random
import sys
from functools import partial
from pathlib import Path


def mix_prompts(corpus, num_prompts=3000, *, prompts_file=None,
                include_domain_mix=True, seed=42):
    """Keep domain/custom prompts first, then fill the total cap from HF."""
    if prompts_file is None:
        return corpus.gather_calibration_prompts(
            num_prompts=num_prompts, prompts_file=None,
            include_domain_mix=include_domain_mix, seed=seed)

    rng = random.Random(seed)
    selected = []
    seen = set()
    tags = []

    def add(items):
        start = len(selected)
        for prompt in items:
            if len(selected) >= num_prompts:
                break
            if prompt not in seen:
                seen.add(prompt)
                selected.append(prompt)
        return len(selected) - start

    domain_count = 0
    if include_domain_mix:
        domain_count = add(corpus.build_domain_prompts(seed=seed))
        tags.append(f"moss-domain({domain_count})")
    local = corpus.load_prompts_from_file(prompts_file)
    rng.shuffle(local)
    local_count = add(local)
    tags.append(f"file:{Path(prompts_file).name}({local_count})")

    remaining = num_prompts - len(selected)
    hf_count = 0
    if remaining > 0:
        hf, labels = corpus.stream_hf_prompts(remaining, seed=seed)
        hf_count = add(hf)
        tags.extend(labels)
        tags.append(f"hf-added({hf_count})")

    rng.shuffle(selected)
    print(f"[prompt mix] domain={domain_count}, custom={local_count}, "
          f"Hugging Face={hf_count}, total={len(selected)}/{num_prompts}",
          flush=True)
    if len(selected) < num_prompts:
        print("[prompt mix] Warning: fewer unique prompts than requested.", flush=True)
    return selected, "+".join(tags)


def main(argv=None):
    """Compatibility entry point, now using the local launcher."""
    from calibration_launch import main as launch
    args=list(sys.argv[1:] if argv is None else argv)
    ridge_lora="--ridge-lora" in args
    args=[arg for arg in args if arg!="--ridge-lora"]
    sys.argv=[sys.argv[0],"--selected-method","ridge_lora" if ridge_lora else "all","--mix-prompts",*args]
    return launch()

if __name__=="__main__":
    raise SystemExit(main())
