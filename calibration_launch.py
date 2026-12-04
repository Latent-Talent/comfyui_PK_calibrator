"""Shared isolated launcher for all calibration inputs and methods."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

METHODS=("procrustes","procrustes_norm","ridge","ridge_norm")

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument("--selected-method",choices=(*METHODS,"all","ridge_lora"),required=True)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--prepared",action="store_true")
    mode.add_argument("--mix-prompts",action="store_true")
    cfg,args=parser.parse_known_args()
    sys.argv=[sys.argv[0]]
    from pk_calibration import engine, prompt_corpus
    from fit_optimizations import Timings,install
    from prepared_calibrate import prepared_prompts
    from prompt_mix import mix_prompts
    if cfg.selected_method=="ridge_lora":
        residual_parser=argparse.ArgumentParser(add_help=False)
        residual_parser.add_argument("--rank",type=int,default=64)
        residual_parser.add_argument("--epochs",type=int,default=3)
        residual_parser.add_argument("--lr",type=float,default=.0001)
        residual_parser.add_argument("--train-batch",type=int,default=256)
        residual_parser.add_argument("--fit-device",choices=["auto","cpu","cuda"],default="auto")
        _,base_args=residual_parser.parse_known_args(args)
    else:base_args=args
    parsed=engine.parse_args(base_args)
    if cfg.prepared:
        def gather(num_prompts=3000,*,prompts_file=None,include_domain_mix=True,seed=42):
            values,label=prepared_prompts(num_prompts,prompts_file=prompts_file)
            with Path(prompts_file).open(encoding="utf-8") as stream:
                n=sum(json.loads(line).get("prepared_split")=="validation" for line in stream if line.strip())
            if n!=parsed.val_prompts:raise ValueError("Prepared validation count differs from requested count.")
            return values,label
        engine.gather_calibration_prompts=gather
    elif parsed.preset=="minimax_h3":
        from pk_calibration.h3_prompt_corpus import gather_h3_prompts
        engine.gather_calibration_prompts=partial(gather_h3_prompts,mix=cfg.mix_prompts)
    elif cfg.mix_prompts:
        engine.gather_calibration_prompts=partial(mix_prompts,prompt_corpus)
    methods=METHODS if cfg.selected_method=="all" else ("ridge",) if cfg.selected_method=="ridge_lora" else (cfg.selected_method,)
    timings=Timings()
    install(engine,methods,timings)
    if cfg.selected_method=="ridge_lora":
        import lora_calibrate
        sys.argv=[sys.argv[0],*args]
        result=timings.timed("ridge_lora_total",lora_calibrate.main)
    else:result=engine.main(base_args)
    report=timings.report()
    path=Path(parsed.out_dir)/f"{parsed.prefix}_performance.json"
    try:path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    except OSError as exc:print("[performance] Could not write optional timing file: "+str(exc),flush=True)
    print("[performance] "+json.dumps(report,allow_nan=False),flush=True)
    return result

if __name__=="__main__":
    raise SystemExit(main())
