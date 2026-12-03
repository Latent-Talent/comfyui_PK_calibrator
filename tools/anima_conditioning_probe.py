"""Offline Anima adapter/activation probe. Run with ComfyUI's Python while idle."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from processing.semantic_pairs import validated


def file_identity(path):
    path=Path(path).resolve(strict=True)
    st=path.stat()
    return [str(path),st.st_size,st.st_mtime_ns]


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def save_cache(path,tensors):
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=".partial-",dir=path.parent)
    os.close(fd)
    try:
        save_file({k:v.detach().cpu().contiguous().clone() for k,v in tensors.items()},tmp)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def read_cache(path):
    from safetensors.torch import load_file
    return load_file(str(path),device="cpu")


def read_pairs(args):
    if args.dataset:
        from prompt_library import PromptLibrary
        if not (args.snapshot/"library.sqlite3").is_file():
            raise ValueError("Expected a prompt library directory.")
        lib=PromptLibrary(args.snapshot)
        info=lib.describe(args.dataset)
        if info["kind"]!="prepared" or not info["metadata"].get("semantic_pairs"):
            raise ValueError("Select a prepared semantic dataset.")
        rows=lib.rows(args.dataset)
    else:
        rows=[json.loads(line) for line in args.snapshot.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs=[]
    seen=set()
    for row in rows:
        if row.get("prepared_split")!=args.split or row.get("prepared_semantic_pair") is not True:continue
        p=validated(row)
        if not p:raise ValueError("Invalid pair in selected split.")
        if p["original_sha256"] in seen:raise ValueError("Duplicate student prompt.")
        seen.add(p["original_sha256"]);pairs.append(p)
    if not pairs:raise ValueError("No prepared semantic pairs in selected split.")
    return pairs[:args.limit]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--comfy-root",type=Path,required=True)
    parser.add_argument("--target",type=Path,required=True,help="Native Qwen3-0.6B text encoder.")
    parser.add_argument("--anima",type=Path,required=True,help="Unquantized Anima diffusion safetensors.")
    parser.add_argument("--source",type=Path,help="Optional larger Qwen source encoder.")
    parser.add_argument("--source-type",default="qwen_image")
    parser.add_argument("--key",type=Path,help="Optional existing Anima Ridge key; requires --source.")
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--split",choices=("train","validation"),default="validation")
    parser.add_argument("--limit",type=int,default=20)
    parser.add_argument("--adapter-device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--adapter-dtype",choices=("float32","bfloat16","float16"),default="float32")
    args=parser.parse_args()
    if args.limit<1 or (args.key and not args.source):parser.error("Positive limit required; --key requires --source.")
    if args.adapter_device=="cpu" and args.adapter_dtype=="float16":parser.error("Use float32 or bfloat16 on CPU.")
    pairs=read_pairs(args)
    sys.path.insert(0,str(args.comfy_root.resolve()))
    sys.argv=[sys.argv[0]]
    import torch
    from pk_calibration.engine import _load_comfy_clip
    from pk_calibration import anima
    from pk_calibration.anima_semantic import native_variants,native_parts,load_adapter,adapted,aligned_metrics
    from pk_calibration.encode import _override_clip_extraction
    from pk_calibration.format import load_key
    from pk_calibration.apply import apply_tensor
    import comfy.model_management as mm
    import comfy.ldm.anima.model as native_model
    import comfy.text_encoders.anima as native_encoder
    if args.adapter_device=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA unavailable.")
    version=["anima-probe-v1",torch.__version__,file_identity(native_model.__file__),file_identity(native_encoder.__file__),
             file_identity(ROOT/"pk_calibration/anima_semantic.py"),file_identity(ROOT/"pk_calibration/encode.py"),file_identity(ROOT/"pk_calibration/anima.py"),
             file_identity(args.comfy_root/"comfy/sd1_clip.py")]
    teacher_sig=signature([version,file_identity(args.target)])
    source_sig=signature([version,file_identity(args.source),args.source_type]) if args.source else None
    key=load_key(args.key) if args.key else None
    if key and (key.meta.target_preset!="anima" or key.meta.source_layer!="last" or key.meta.source_layer_norm
                or key.meta.source_template or key.meta.strip_prefix_mode or key.is_multilayer or key.d_target!=1024
                or key.target_prefix is not None or key.target_suffix is not None):
        raise ValueError("Use a raw-last-layer Anima baseline key matching the selected source.")
    def location(stage,ident,p):
        return args.cache/stage/ident/(signature([p["original_sha256"],p["enhanced_sha256"]])+".safetensors")
    def release():
        import gc
        gc.collect();mm.unload_all_models();mm.soft_empty_cache()
    missing=[p for p in pairs if not location("teacher",teacher_sig,p).is_file()]
    if missing:
        clip=_load_comfy_clip(str(args.target),"stable_diffusion")
        try:
            for i,p in enumerate(missing,1):
                with torch.no_grad():
                    a,b,_=native_variants(clip,p["original"],p["enhanced"])
                    tensors={}
                    for name,c in (("original",a),("enhanced",b)):
                        h,ids,w=native_parts(c)
                        tensors.update({name+"_hidden":h,name+"_ids":ids,name+"_weights":w})
                    save_cache(location("teacher",teacher_sig,p),tensors)
                print(f"Teacher {i}/{len(missing)}",flush=True)
        finally:
            del clip;release()
    if args.source:
        missing=[p for p in pairs if not location("source",source_sig,p).is_file()]
        if missing:
            clip=_load_comfy_clip(str(args.source),args.source_type)
            anima.validate_source(clip)
            try:
                for i,p in enumerate(missing,1):
                    tokens=anima.source_tokens(clip,p["original"])
                    clip.clip_layer(None)
                    with torch.no_grad(),_override_clip_extraction(clip.cond_stage_model,"last",False):
                        out=clip.encode_from_tokens(tokens,return_dict=True)["cond"]
                    if out.ndim!=3 or out.shape[0]!=1 or not bool(torch.isfinite(out).all()):
                        raise ValueError("Invalid source activation tensor.")
                    save_cache(location("source",source_sig,p),{"hidden":out})
                    print(f"Source {i}/{len(missing)}",flush=True)
            finally:
                del clip;release()
    adapter_sig=signature([version,teacher_sig,source_sig,file_identity(args.anima),file_identity(args.key) if key else None,
                           args.adapter_device,args.adapter_dtype])
    adapter=None
    report=[]
    for i,p in enumerate(pairs,1):
        path=location("adapter",adapter_sig,p)
        if not path.is_file():
            if adapter is None:
                adapter=load_adapter(args.anima,args.adapter_device,getattr(torch,args.adapter_dtype))
            t=read_cache(location("teacher",teacher_sig,p))
            with torch.no_grad():
                outputs={}
                for name,context,query in (("native_original","original","original"),("native_enhanced","enhanced","enhanced"),
                                           ("shared_query","enhanced","original")):
                    outputs[name]=adapted(adapter,t[context+"_hidden"],t[query+"_ids"],t[query+"_weights"],pad=False)
                if key:
                    x=read_cache(location("source",source_sig,p))["hidden"]
                    projected=apply_tensor(x,key.weight,key.mu_x,key.mu_y)
                    outputs["baseline_plato"]=adapted(adapter,projected,t["original_ids"],t["original_weights"],pad=False)
                save_cache(path,outputs)
        out=read_cache(path)
        a,b=out["native_original"],out["shared_query"]
        row=dict(pair_id=p["original_sha256"],enhanced_id=p["enhanced_sha256"],changed=p["original"]!=p["enhanced"],
                 original_queries=a.shape[1],enhanced_queries=out["native_enhanced"].shape[1],
                 shared_vs_original=aligned_metrics(b,a))
        if "baseline_plato" in out:row["plato_vs_original"]=aligned_metrics(out["baseline_plato"],a);row["plato_vs_shared"]=aligned_metrics(out["baseline_plato"],b)
        report.append(row)
        print(f"Adapter {i}/{len(pairs)}",flush=True)
    result=dict(version=1,teacher_cache=teacher_sig,source_cache=source_sig,adapter_cache=adapter_sig,split=args.split,
                note="Aligned metrics use original T5 queries, exclude zero padding, and do not measure prompt adherence. Native enhanced uses different queries.",
                pairs=report)
    dest=args.cache/("report-"+signature([adapter_sig,args.split,[p["original_sha256"] for p in pairs]])[:16]+".json")
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Report:",dest,flush=True)


if __name__=="__main__":
    main()
