"""Optional frozen-encoder low-rank refinement of local ridge keys."""
import argparse, json, sys, tempfile, random
from pathlib import Path
import torch
import torch.nn.functional as F

class TrainingBatchRecorder:
    """Spool aligned training-only batches independently of statistics backend."""
    def __init__(self,directory):
        self.directory=Path(directory)
        self.files={}
        self.tokens={}

    def __call__(self,layer,x,y):
        if x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or not len(x):
            raise ValueError("Invalid residual training batch")
        directory=self.directory/str(layer)
        directory.mkdir(parents=True,exist_ok=True)
        files=self.files.setdefault(layer,[])
        path=directory/f"{len(files):07d}.pt"
        # Retain actual cached BF16/FP16 inputs. Forcing BF16 donor values
        # into FP16 can round/overflow them before refinement.
        torch.save((x.detach().cpu().contiguous(),y.detach().cpu().contiguous()),path)
        files.append(path)
        self.tokens[layer]=self.tokens.get(layer,0)+len(x)

    def validate(self,stats):
        for i,st in enumerate(stats):
            if not self.files.get(i) or self.tokens.get(i)!=st.token_count:
                raise RuntimeError(f"Missing residual training activations for layer {i+1}: "
                                   f"recorded {self.tokens.get(i,0)}, expected {st.token_count}")


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--train-batch", type=int, default=256)
    p.add_argument("--fit-device", choices=["auto","cpu","cuda"], default="auto")
    cfg, argv=p.parse_known_args()
    sys.argv=[sys.argv[0]]
    from pk_calibration import engine
    from pk_calibration.format import load_key, save_key
    from safetensors.torch import save_file
    args=engine.parse_args(argv)
    device=("cuda" if torch.cuda.is_available() else "cpu") if cfg.fit_device=="auto" else cfg.fit_device
    dtype={"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":torch.float32}[args.save_dtype]
    with tempfile.TemporaryDirectory(prefix="plato_residual_") as tmp:
        original_fit=engine._fit_multilayer_and_export
        recorder=TrainingBatchRecorder(tmp)

        def fit(stats_per_layer,val_x_per_layer,val_y_per_layer,val_content_mask,**kw):
            # Fail before expensive fitting if the recording contract is broken.
            recorder.validate(stats_per_layer)
            print(f"[lora] Recorded {sum(len(v) for v in recorder.files.values())} aligned training batches across {len(stats_per_layer)} layers",flush=True)
            kw.pop("methods",None)
            summary=original_fit(stats_per_layer,val_x_per_layer,val_y_per_layer,val_content_mask,**kw)
            out,prefix=kw["out_dir"],kw["file_prefix"]
            key=load_key(out/f"{prefix}_ridge.safetensors")
            multilayer=key.weight.ndim==3
            weights=key.weight if multilayer else key.weight.unsqueeze(0)
            mxs=key.mu_x if multilayer else key.mu_x.unsqueeze(0)
            mys=key.mu_y if multilayer else key.mu_y.unsqueeze(0)
            merged=[]; factors={}; reports=[]
            for i,st in enumerate(stats_per_layer):
                torch.manual_seed(args.seed+i)
                rng=random.Random(args.seed+i)
                w,mx,my=[t.to(device=device,dtype=torch.float32) for t in (weights[i],mxs[i],mys[i])]
                rank=min(cfg.rank,*w.shape)
                a=torch.nn.Parameter(torch.empty(rank,w.shape[1],device=device))
                torch.nn.init.kaiming_uniform_(a,a=5**.5)
                b=torch.nn.Parameter(torch.zeros(w.shape[0],rank,device=device))
                opt=torch.optim.AdamW([a,b],lr=cfg.lr,weight_decay=0)
                vx,vy=val_x_per_layer[i],val_y_per_layer[i]
                if len(vx)<2: raise RuntimeError("Need at least two validation tokens.")
                cut=len(vx)//2
                @torch.no_grad()
                def score(weight,xs,ys):
                    error=energy=cos=0.; n=0
                    for x,y in zip(xs.split(cfg.train_batch),ys.split(cfg.train_batch)):
                        x,y=x.to(device=device,dtype=torch.float32),y.to(device=device,dtype=torch.float32)
                        pred=F.linear(x-mx,weight)+my
                        error+=(pred-y).square().sum().item()
                        energy+=y.square().sum().item()
                        cos+=F.cosine_similarity(pred,y,dim=-1).sum().item()
                        n+=len(y)
                    return {"rel_l2":(error/max(energy,1e-20))**.5,"token_cosine":cos/max(n,1)}
                baseline=score(w,vx[:cut],vy[:cut]); best=baseline
                ba=a.detach().clone(); bb=b.detach().clone(); selected=0
                with torch.enable_grad():
                    for epoch in range(cfg.epochs):
                        files=list(recorder.files[i]); rng.shuffle(files)
                        for file in files:
                            x,y=torch.load(file,map_location="cpu",weights_only=True)
                            for ix in torch.randperm(len(x)).split(cfg.train_batch):
                                xx=x[ix].to(device=device,dtype=torch.float32)-mx
                                yy=y[ix].to(device=device,dtype=torch.float32)
                                opt.zero_grad(set_to_none=True)
                                pred=F.linear(xx,w)+my+F.linear(F.linear(xx,a),b)
                                loss=(pred-yy).square().mean()/yy.square().mean().clamp_min(1e-8)
                                if not torch.isfinite(loss): raise RuntimeError("Nonfinite residual loss")
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_([a,b],1.)
                                opt.step()
                        with torch.no_grad():
                            candidate=(w+b@a).to(dtype).float()
                            m=score(candidate,vx[:cut],vy[:cut])
                            if m["rel_l2"]<best["rel_l2"]:
                                best=m; ba=a.detach().clone(); bb=b.detach().clone(); selected=epoch+1
                        print(f"[lora] {i*cfg.epochs+epoch+1}/{len(stats_per_layer)*cfg.epochs} epochs",flush=True)
                with torch.no_grad():
                    candidate=(w+bb@ba).to(dtype).float()
                    reports.append({"layer":i,"selected_epoch":selected,"selection_ridge":baseline,"selection_lora":best,
                                    "test_ridge":score(w,vx[cut:],vy[cut:]),"test_lora":score(candidate,vx[cut:],vy[cut:])})
                    merged.append(candidate.to(dtype).cpu())
                    factors[f"layer.{i}.lora_A"]=ba.cpu().contiguous()
                    factors[f"layer.{i}.lora_B"]=bb.cpu().contiguous()
                del opt,a,b,ba,bb,w,mx,my,candidate
            key.weight=torch.stack(merged) if multilayer else merged[0]
            key.meta.method="ridge_lora"
            key.meta.notes+="; residual low-rank projection; token-split validation, not independent prompt test"
            key.meta.metrics={k:sum(r["test_lora"][k] for r in reports)/len(reports) for k in ("rel_l2","token_cosine")}
            save_key(key,out/f"{prefix}_ridge_lora.safetensors",dtype=dtype)
            save_file(factors,str(out/f"{prefix}_residual.lora"),metadata={"format":"plato_residual_v1","scale":"1","base":f"{prefix}_ridge.safetensors"})
            (out/f"{prefix}_lora_report.json").write_text(json.dumps(reports,indent=2),encoding="utf-8")
            summary["ridge_lora"]=key.meta.metrics
            return summary
        engine._fit_multilayer_and_export=fit
        try:
            return engine.main(argv,training_batch_recorder=recorder)
        finally:
            engine._fit_multilayer_and_export=original_fit

if __name__=="__main__":
    raise SystemExit(main())
