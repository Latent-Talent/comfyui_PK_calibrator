"""Opt-in prompt mixing launcher; never edits the upstream installation."""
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
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--ridge-lora", action="store_true")
    cfg, args = parser.parse_known_args(argv)
    sys.path.insert(0, str(Path(cfg.upstream).resolve()))
    from scripts import calibrate_comfy, prompt_corpus

    # Patch only this subprocess's reference to the corpus collector.
    calibrate_comfy.gather_calibration_prompts = partial(mix_prompts, prompt_corpus)
    if cfg.ridge_lora:
        from lora_calibrate import main as lora_main
        sys.argv=[sys.argv[0],"--upstream",cfg.upstream,*args]
        return lora_main()
    return calibrate_comfy.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
