"""Use an immutable prepared snapshot in the local calibrator subprocess."""
import argparse
import json
import sys
from pathlib import Path

def prepared_prompts(num_prompts=3000, *, prompts_file=None, include_domain_mix=True, seed=42):
    if not prompts_file:
        raise ValueError("Prepared calibration requires a snapshot.")
    rows=[]
    with Path(prompts_file).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip(): rows.append(json.loads(line))
    if len(rows)!=num_prompts:
        raise ValueError("Prepared snapshot count does not match calibration settings.")
    if any(row.get("prepared_semantic_pair") is True for row in rows):
        raise ValueError("This is an Anima semantic-pair snapshot. Standard calibration does not train semantic distillation; choose a normal prepared dataset.")
    values=[row["prompt"] for row in rows]
    if len(set(" ".join(v.casefold().split()) for v in values))!=len(values):
        raise ValueError("Prepared snapshot contains duplicate prompts.")
    splits=[row.get("prepared_split") for row in rows]
    if any(s not in ("validation","train") for s in splits):
        raise ValueError("Prepared snapshot has invalid split labels.")
    n=splits.count("validation")
    if not 1<=n<=len(values)//10 or splits!=["validation"]*n+["train"]*(len(values)-n):
        raise ValueError("Prepared snapshot split order is invalid.")
    print(f"[prepared] {len(values)} prompts; {n} validation; no domain or HF additions.",flush=True)
    return values,"prepared:"+Path(prompts_file).stem

def main():
    """Compatibility entry point, now using the local launcher."""
    from calibration_launch import main as launch
    args=list(sys.argv[1:])
    ridge_lora="--ridge-lora" in args
    args=[arg for arg in args if arg!="--ridge-lora"]
    sys.argv=[sys.argv[0],"--selected-method","ridge_lora" if ridge_lora else "all","--prepared",*args]
    return launch()

if __name__=="__main__":
    raise SystemExit(main())
