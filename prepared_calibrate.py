"""Use an immutable prepared snapshot in the upstream calibrator subprocess."""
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
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--upstream",required=True)
    parser.add_argument("--ridge-lora",action="store_true")
    cfg,args=parser.parse_known_args()
    sys.path.insert(0,str(Path(cfg.upstream).resolve()))
    from scripts import calibrate_comfy
    # Validate the supplied split against the actual upstream request.
    def gather(num_prompts=3000, *, prompts_file=None, include_domain_mix=True, seed=42):
        values,label=prepared_prompts(num_prompts,prompts_file=prompts_file)
        with Path(prompts_file).open(encoding="utf-8") as stream:
            n=sum(json.loads(line).get("prepared_split")=="validation" for line in stream if line.strip())
        val_parser=argparse.ArgumentParser(add_help=False)
        val_parser.add_argument("--val-prompts",type=int,required=True)
        val,_=val_parser.parse_known_args(args)
        if n!=val.val_prompts:
            raise ValueError("Prepared validation count does not match requested count.")
        return values,label
    calibrate_comfy.gather_calibration_prompts=gather
    if cfg.ridge_lora:
        from lora_calibrate import main as lora_main
        sys.argv=[sys.argv[0],"--upstream",cfg.upstream,*args]
        return lora_main()
    return calibrate_comfy.main(args)

if __name__=="__main__":
    raise SystemExit(main())
