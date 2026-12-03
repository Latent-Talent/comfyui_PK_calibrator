"""Generate a reproducible native Anima teacher comparison manifest (no GPU)."""
import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from processing.semantic_pairs import validated


def cases(rows,split="validation",limit=20,seeds=(42,),sample_seed=42):
    eligible={}
    for row in rows:
        if row.get("prepared_semantic_pair") is not True or row.get("prepared_split")!=split:
            continue
        pair=validated(row)
        if pair is None:
            raise ValueError("Invalid semantic pair in selected split.")
        ident=pair["original_sha256"]
        if ident in eligible:
            raise ValueError("Duplicate original in benchmark split.")
        eligible[ident]=pair
    if not eligible:
        raise ValueError("No semantic pairs in selected split.")
    pairs=list(eligible.values())
    random.Random(sample_seed).shuffle(pairs)
    for pair in pairs[:limit]:
        for seed in seeds:
            for variant in ("original","enhanced"):
                yield dict(pair_id=pair["original_sha256"],variant=variant,
                           seed=seed,prompt=pair[variant],split=split)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path,help="Prepared JSONL snapshot, or prompt-library directory when --dataset is supplied.")
    parser.add_argument("--dataset",help="Load a prepared dataset directly from this prompt-library directory.")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--split",choices=("validation","train"),default="validation")
    parser.add_argument("--limit",type=int,default=20)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    parser.add_argument("--sample-seed",type=int,default=42)
    args=parser.parse_args()
    if args.limit<1 or any(not 0<=s<2**64 for s in args.seeds) or len(set(args.seeds))!=len(args.seeds):
        parser.error("Use a positive limit and distinct unsigned 64-bit seeds.")
    if args.dataset:
        from prompt_library import PromptLibrary
        if not (args.snapshot/"library.sqlite3").is_file():
            parser.error("The supplied prompt-library directory does not contain library.sqlite3.")
        library=PromptLibrary(args.snapshot)
        info=library.describe(args.dataset)
        if info["kind"]!="prepared" or not info["metadata"].get("semantic_pairs"):
            parser.error("Select a prepared Anima semantic dataset.")
        rows=library.rows(args.dataset)
    else:
        with args.snapshot.open(encoding="utf-8") as stream:
            rows=[json.loads(line) for line in stream if line.strip()]
    result=list(cases(rows,args.split,args.limit,args.seeds,args.sample_seed))
    with args.output.open("x",encoding="utf-8") as stream:
        for row in result: stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    print(f"Wrote {len(result)} benchmark cases to {args.output}")


if __name__=="__main__":
    main()
