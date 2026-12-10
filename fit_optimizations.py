"""CPU FP64 optimization: preserve engine math, share paired solutions."""
import inspect
import math
from pathlib import Path
import tempfile
import time
from collections import defaultdict
import torch
import importlib
pm=importlib.import_module("pk_calibration.math")

_EPS=getattr(pm,"_EPS",1e-12)
REFERENCE_FINGERPRINTS={"fit_ridge":1822421982,"fit_procrustes":2163793006}
EXPORT_FINGERPRINT=3457807630


def fingerprint(fn):
    h=2166136261
    for ch in inspect.getsource(fn).strip():
        h=((h^ord(ch))*16777619)&0xffffffff
    return h


def key(st,mx,my,matrix,method,scale,alpha=None):
    return pm.PlatoKey(weight=matrix.T.contiguous().to(torch.float32),
                       mu_x=mx.to(torch.float32),mu_y=my.to(torch.float32),
                       meta=pm._base_meta(st,None,method=method,scale=scale,ridge_alpha=alpha),
                       scale=scale,target_token_rms=st.target_token_rms,
                       source_token_rms=st.source_token_rms)


def ridge_pair(stats,*,val_x=None,val_y=None):
    # Identical engine FP64 solve and alpha scoring; compute both scales
    # before casting weights to the original FP32 key representation.
    alpha=None
    alphas=(1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.0,3.0)
    mu_x, mu_y, m_xx, m_xy, m_yy = stats.centered()

    evals, evecs = torch.linalg.eigh(m_xx)
    evals = evals.clamp_min(0.0)
    mean_eig = float(evals.mean().clamp_min(_EPS).item())
    # Precompute Q^T M_xy once so solving for any alpha is O(d_x^2 * d_y) via one matmul.
    qt_mxy = evecs.T @ m_xy  # [d_x, d_y]

    def _solve_for(a_val: float) -> torch.Tensor:
        lam = a_val * mean_eig
        inv = 1.0 / (evals + lam)
        return evecs @ (inv.unsqueeze(1) * qt_mxy)  # [d_x, d_y]

    if alpha is not None:
        best_alpha = float(alpha)
        a_mat = _solve_for(best_alpha)
    elif val_x is not None and val_y is not None and val_x.shape[0] > 0:
        vx_c = val_x.detach().to(device="cpu", dtype=torch.float64) - mu_x
        vy = val_y.detach().to(device="cpu", dtype=torch.float64)
        vy_c = vy - mu_y
        vy_c_norm = vy_c.norm(dim=-1).clamp_min(_EPS)

        best_score = -1e9
        best_alpha = 1e-2
        best_a = None
        for cand in alphas:
            cand_a = _solve_for(float(cand))
            pred_c = vx_c @ cand_a
            pred_c_norm = pred_c.norm(dim=-1).clamp_min(_EPS)
            centered_cos = float(((pred_c * vy_c).sum(dim=-1) / (pred_c_norm * vy_c_norm)).mean().item())
            # Mild penalty for large L2 mismatch so we don't pick wildly ill-conditioned alpha.
            mse_ratio = float(((pred_c - vy_c).pow(2).sum() / vy_c.pow(2).sum().clamp_min(_EPS)).item())
            score = centered_cos - 0.1 * mse_ratio
            if score > best_score:
                best_score = score
                best_alpha = float(cand)
                best_a = cand_a
        assert best_a is not None
        a_mat = best_a
    else:
        best_alpha = 1e-2
        a_mat = _solve_for(best_alpha)

    plain=key(stats,mu_x,mu_y,a_mat,"ridge",1.0,best_alpha)
    pred_energy=float(torch.sum((m_xx @ a_mat) * a_mat).clamp_min(_EPS).item())
    target_energy=float(torch.trace(m_yy).clamp_min(_EPS).item())
    scale=math.sqrt(target_energy/pred_energy)
    return plain,key(stats,mu_x,mu_y,a_mat*scale,"ridge_norm",scale,best_alpha)


def procrustes_pair(stats):
    mu_x, mu_y, m_xx, m_xy, m_yy = stats.centered()
    u, s_vals, vt = torch.linalg.svd(m_xy, full_matrices=False)
    # R: [d_x, d_y]
    r_mat = u @ vt

    # Projected source variance: tr(R^T M_xx R) = tr(U^T M_xx U)
    # (Equals tr(M_xx) when d_x <= d_y; strictly smaller when d_x > d_y.)
    proj_energy = float(torch.sum(u * (m_xx @ u)).clamp_min(_EPS).item())
    target_energy = float(torch.trace(m_yy).clamp_min(_EPS).item())

    scale=float(s_vals.sum().item())/proj_energy
    plain=key(stats,mu_x,mu_y,scale*r_mat,"procrustes",scale)
    scale=math.sqrt(target_energy/proj_energy)
    return plain,key(stats,mu_x,mu_y,scale*r_mat,"procrustes_norm",scale)


def parity_check():
    """Enable shared fitting only with the inspected engine solver version."""
    try:
        for name,expected in REFERENCE_FINGERPRINTS.items():
            if fingerprint(getattr(pm,name))!=expected:return False,"engine solver source changed"
        g=torch.Generator(device="cpu").manual_seed(12951)
        for dx,dy,rank in ((13,7,13),(7,13,7),(12,8,3)):
            x=torch.randn(96,rank,dtype=torch.float64,generator=g) @ torch.randn(rank,dx,dtype=torch.float64,generator=g)
            y=x @ torch.randn(dx,dy,dtype=torch.float64,generator=g)+.05*torch.randn(96,dy,dtype=torch.float64,generator=g)
            st=pm.SufficientStats(dx,dy);st.update(x[:72],y[:72])
            vx,vy=x[72:],y[72:]
            candidates=(*procrustes_pair(st),*ridge_pair(st,val_x=vx,val_y=vy))
            refs=(pm.fit_procrustes(st,scale_mode="ls"),pm.fit_procrustes(st,scale_mode="variance"),
                  pm.fit_ridge(st,val_x=vx,val_y=vy),pm.fit_ridge(st,val_x=vx,val_y=vy,match_variance=True))
            for a,b in zip(candidates,refs):
                if a.meta.method!=b.meta.method or a.meta.ridge_alpha!=b.meta.ridge_alpha:
                    return False,"method/alpha mismatch"
                if not math.isclose(a.scale,b.scale,rel_tol=1e-10,abs_tol=1e-12):
                    return False,"scale mismatch"
                for name in ("weight","mu_x","mu_y"):
                    av,bv=getattr(a,name),getattr(b,name)
                    if not torch.isfinite(av).all() or not torch.allclose(av,bv,rtol=1e-6,atol=1e-7):
                        return False,"tensor parity mismatch"
        return True,"CPU FP64 reference parity passed"
    except Exception as exc:
        return False,str(exc)


class Timings:
    def __init__(self):
        self.seconds=defaultdict(float);self.calls=defaultdict(int);self.notes={}
        self.started=time.perf_counter()

    def timed(self,name,fn,*args,**kwargs):
        start=time.perf_counter()
        try:return fn(*args,**kwargs)
        finally:
            self.seconds[name]+=time.perf_counter()-start;self.calls[name]+=1

    def report(self):
        return dict(elapsed_seconds=round(time.perf_counter()-self.started,3),
                    seconds={k:round(v,3) for k,v in self.seconds.items()},
                    calls=dict(self.calls),notes=self.notes,
                    timing_note="Nested timings overlap; do not sum them.")


def install(engine,methods,timings,*,accelerate=False):
    original_export=engine._fit_multilayer_and_export
    original_stats=engine.SufficientStats
    original_ridge=engine.fit_ridge
    original_proc=engine.fit_procrustes
    from pk_calibration import gpu_fit
    selective="methods" in inspect.signature(original_export).parameters
    try:
        compatible=(original_ridge is pm.fit_ridge and original_proc is pm.fit_procrustes
                    and fingerprint(original_export)==EXPORT_FINGERPRINT)
    except (OSError,TypeError):
        compatible=False
    shared,reason=parity_check() if len(methods)==4 and selective and compatible else (False,"original solver path")
    timings.notes.update(requested_methods=list(methods),shared_solutions=shared,shared_solution_check=reason,selective_export=selective,cuda_validation=bool(accelerate))
    print("[fit] "+("Shared FP64 solutions enabled." if shared else "Using original solvers: "+reason),flush=True)
    if not selective:print("[fit] This engine version cannot select methods; using its original exporter.",flush=True)

    class TimedStats(original_stats):
        def update(self,*args,**kwargs):
            return timings.timed("statistics_update",super().update,*args,**kwargs)
    engine.SufficientStats=TimedStats
    for attr,metric in (("gather_calibration_prompts","gather_prompts"),
                        ("_load_comfy_clip","load_encoder"),("_unload_comfy_clip","unload_encoder"),
                        ("evaluate_key","validation"),("save_key","save_key")):
        original=getattr(engine,attr,None)
        if accelerate and attr=="evaluate_key" and original is pm.evaluate_key:
            original=gpu_fit.evaluate_auto
        if original is not None:
            def wrapper(*args,_fn=original,_metric=metric,**kwargs):
                return timings.timed(_metric,_fn,*args,**kwargs)
            setattr(engine,attr,wrapper)
    encode_orig=engine._encode_comfy_batches
    def encode(*args,**kwargs):
        return timings.timed("encode_"+str(kwargs.get("tag","unknown")),encode_orig,*args,**kwargs)
    engine._encode_comfy_batches=encode

    def export(stats_per_layer,*args,**kwargs):
        if selective:kwargs["methods"]=tuple(methods)
        # Spill just the paired FP32 weights to job-local scratch, preserving
        # scalar metadata in memory. Never cache extra FP64 matrices across layers.
        with tempfile.TemporaryDirectory(prefix="pk_fit_pair_") as temp:
            saved={};indices={id(st):i for i,st in enumerate(stats_per_layer)}
            def stash(family,st,k):
                path=Path(temp)/(family+"_"+str(indices[id(st)])+".pt")
                try:
                    torch.save({"weight":k.weight},path)
                    saved[(family,id(st))]=(path,{n:v for n,v in vars(k).items() if n!="weight"})
                except (OSError,RuntimeError,ValueError):
                    try:path.unlink(missing_ok=True)
                    except OSError:pass
                    print("[fit] Scratch write failed; normalized variant will use reference solver.",flush=True)
            def take(family,st):
                item=saved.pop((family,id(st)),None)
                if item is None:return None
                path,attrs=item
                try:
                    return pm.PlatoKey(weight=torch.load(path,map_location="cpu",weights_only=True)["weight"],**attrs)
                except (OSError,RuntimeError,ValueError,KeyError):
                    print("[fit] Scratch read failed; using reference solver.",flush=True)
                    return None
                finally:
                    try:path.unlink(missing_ok=True)
                    except OSError:pass
            def solve(family,st,a,kw):
                norm=kw.get("match_variance",False) if family=="ridge" else kw.get("scale_mode")=="variance"
                name=family+("_norm" if norm else "")
                orig=original_ridge if family=="ridge" else original_proc
                valid=not a and (set(kw)<={"val_x","val_y","match_variance"} if family=="ridge" else set(kw)<={"scale_mode"} and kw.get("scale_mode","ls") in ("ls","variance"))
                start=time.perf_counter()
                try:
                    if accelerate and valid and family=="ridge" and original_ridge is pm.fit_ridge:
                        hit=take(family,st) if norm else None
                        if hit is not None:
                            timings.calls["ridge_shared_reuse"]+=1
                            return hit
                        pair=timings.timed("ridge_cuda_sweep",gpu_fit.ridge_cuda_pair,st,
                                           val_x=kw.get("val_x"),val_y=kw.get("val_y"),
                                           normalized=norm or "ridge_norm" in methods)
                        if pair is not None:
                            plain,other=pair
                            if not norm and other is not None:
                                stash(family,st,other)
                            return other if norm else plain
                    if shared and valid:
                        if norm:
                            hit=take(family,st)
                            if hit is not None:
                                timings.calls[family+"_shared_reuse"]+=1
                                return hit
                        else:
                            pair_fn=ridge_pair if family=="ridge" else procrustes_pair
                            pair_kw={"val_x":kw.get("val_x"),"val_y":kw.get("val_y")} if family=="ridge" else {}
                            pair=None
                            try:
                                pair=timings.timed(family+"_shared_solve",pair_fn,st,**pair_kw)
                            except (RuntimeError,ValueError,TypeError,AttributeError) as exc:
                                print("[fit] Shared solve failed; using reference solver: "+str(exc),flush=True)
                            if pair is not None:
                                plain,other=pair
                                stash(family,st,other)
                                return plain
                    return timings.timed(family+"_reference_solve",orig,st,*a,**kw)
                finally:
                    print(f"[fit layer] {name} {indices[id(st)]+1}/{len(stats_per_layer)} · {time.perf_counter()-start:.2f}s",flush=True)
            engine.fit_ridge=lambda st,*a,**kw:solve("ridge",st,a,kw)
            engine.fit_procrustes=lambda st,*a,**kw:solve("procrustes",st,a,kw)
            try:return timings.timed("fit_and_export",original_export,stats_per_layer,*args,**kwargs)
            finally:
                engine.fit_ridge=original_ridge
                engine.fit_procrustes=original_proc
    engine._fit_multilayer_and_export=export
