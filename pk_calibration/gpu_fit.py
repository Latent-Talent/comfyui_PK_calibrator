"""Memory-bounded mixed-precision calibration for Krea2/MOSS.

FP32 IEEE GEMMs on batch-centered data, FP64 raw moment reconstruction and
accumulation. Final eigensolve/SVD remain FP64 CPU; validation scoring uses
CUDA when admitted. No persistent GPU allocations across calibration jobs.
"""
from contextlib import contextmanager
import gc
import math
import time
import torch
from .math import SufficientStats, _EPS, _base_meta, evaluate_key
from .format import PlatoKey

MIB=1<<20
GIB=1<<30
PRESETS={"krea2","moss_image"}
FIELDS=("sum_x","sum_y","sum_xx","sum_xy","sum_yy")
ALPHAS=(1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2,3e-2,1e-1,3e-1,1.,3.)


@contextmanager
def ieee_fp32(device):
    if torch.device(device).type!="cuda":
        yield
        return
    backend=torch.backends.cuda.matmul
    if hasattr(backend,"fp32_precision"):
        old=backend.fp32_precision
        backend.fp32_precision="ieee"
        try:
            yield
        finally:
            backend.fp32_precision=old
    else:
        old=backend.allow_tf32
        backend.allow_tf32=False
        try:
            yield
        finally:
            backend.allow_tf32=old


def cuda_budget(required):
    if not torch.cuda.is_available():
        return None
    device=torch.device("cuda",torch.cuda.current_device())
    free,_=torch.cuda.mem_get_info(device)
    return device if free>=int(required)+512*MIB else None


def stats_bytes(dx,dy):
    return 8*(dx+dy+dx*dx+dx*dy+dy*dy)


def stats_budget(layers,dx,dy,rows=2048):
    # All accumulator matrices stay resident until the join finishes.
    # Include centered batch, FP32 partial products, FP64 reconstruction
    # and a conservative GEMM/allocator allowance.
    return layers*stats_bytes(dx,dy)+3*stats_bytes(dx,dy)+32*rows*(dx+dy)+256*MIB


class GPUStats(SufficientStats):
    def __init__(self,dx,dy,device):
        self.device=torch.device(device)
        self.checked=False
        super().__init__(dx,dy)

    def __post_init__(self):
        self.sum_x=torch.zeros(self.d_x,dtype=torch.float64,device=self.device)
        self.sum_y=torch.zeros(self.d_y,dtype=torch.float64,device=self.device)
        self.sum_xx=torch.zeros((self.d_x,self.d_x),dtype=torch.float64,device=self.device)
        self.sum_xy=torch.zeros((self.d_x,self.d_y),dtype=torch.float64,device=self.device)
        self.sum_yy=torch.zeros((self.d_y,self.d_y),dtype=torch.float64,device=self.device)

    def finish(self):
        for name in FIELDS:
            setattr(self,name,getattr(self,name).cpu())
        self.device=torch.device("cpu")

    @torch.no_grad()
    def _partials(self,x,y):
        # FP64 centering avoids cancellation from large constant channels.
        # Only the large products are FP32. Reconstruct raw moments in FP64
        # to preserve the existing SufficientStats solver contract.
        x=x.detach().to(self.device,dtype=torch.float64)
        y=y.detach().to(self.device,dtype=torch.float64)
        n=x.shape[0]
        sx,sy=x.sum(0),y.sum(0)
        mx,my=sx/n,sy/n
        xc,yc=(x-mx).float(),(y-my).float()
        with ieee_fp32(self.device), torch.autocast(device_type=self.device.type,enabled=False):
            xx=(xc.T@xc).double()+torch.outer(sx,mx)
            xy=(xc.T@yc).double()+torch.outer(sx,my)
            yy=(yc.T@yc).double()+torch.outer(sy,my)
        if not self.checked:
            # Check real feature samples on the first batch of every layer,
            # including centered cross-covariance and raw moment recovery.
            nx=min(32,self.d_x)
            ny=min(32,self.d_y)
            a,b=x[:,:nx],y[:,:ny]
            for actual,want in ((xx[:nx,:nx],a.T@a),(xy[:nx,:ny],a.T@b),(yy[:ny,:ny],b.T@b)):
                err=(actual-want).norm()/want.norm().clamp_min(_EPS)
                if not bool(torch.isfinite(err)) or float(err)>2e-5:
                    raise ArithmeticError("GPU covariance sample failed FP64 parity")
            self.checked=True
        # Compute the RMS sums from the exact FP64 batch inputs.
        return sx,sy,xx,xy,yy,float(x.square().sum().item()),float(y.square().sum().item())

    @torch.no_grad()
    def update(self,x,y,weights=None,num_prompts=0):
        if x.ndim!=2 or y.ndim!=2 or x.shape!=(y.shape[0],self.d_x) or y.shape[1]!=self.d_y:
            raise ValueError("Invalid GPU statistics input geometry")
        if x.shape[0]==0:
            return
        if self.device.type=="cpu" and getattr(self,"_cpu_fallback",False):
            return super().update(x,y,weights,num_prompts)
        if weights is not None:
            self.finish()
            self._cpu_fallback=True
            return super().update(x,y,weights,num_prompts)
        # Compute all partials before mutating the accumulated statistics.
        # Only recover allocation/parity failures before commit; never replay
        # an update that may have partially changed the moments.
        fallback=None
        try:
            partials=self._partials(x,y)
        except (torch.OutOfMemoryError,ArithmeticError) as exc:
            fallback=str(exc)
        if fallback is not None:
            self.finish()
            self._cpu_fallback=True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[stats] GPU layer fallback to CPU: "+fallback,flush=True)
            return super().update(x,y,weights,num_prompts)
        for name,value in zip(FIELDS,partials[:5]):
            getattr(self,name).add_(value)
        self.sum_x_norm_sq+=partials[5]
        self.sum_y_norm_sq+=partials[6]
        self.weight_sum+=x.shape[0]
        self.token_count+=x.shape[0]
        self.prompt_count+=int(num_prompts)


def make_stats(cpu_class,layers,dx,dy,enabled):
    need=stats_budget(layers,dx,dy)
    device=cuda_budget(need) if enabled else None
    if device is not None:
        result=[]
        try:
            for _ in range(layers):
                result.append(GPUStats(dx,dy,device))
        except torch.OutOfMemoryError:
            result.clear()
        else:
            print(f"[stats] CUDA centered FP32 products / FP64 accumulation; {layers} layers; estimated peak {need/GIB:.2f} GiB",flush=True)
            return result
        gc.collect()
        torch.cuda.empty_cache()
    print("[stats] CPU FP64 accumulation"+(" (CUDA unavailable or insufficient free VRAM)" if enabled else ""),flush=True)
    return [cpu_class(dx,dy) for _ in range(layers)]


def finish_stats(stats):
    for st in stats:
        if isinstance(st,GPUStats):
            st.finish()
    if any(isinstance(st,GPUStats) for st in stats) and torch.cuda.is_available():
        torch.cuda.empty_cache()


def validation_budget(n,dx,dy):
    # Resident projected eigenbasis plus target, chunk-sized prediction and
    # intermediates; evaluation uses more arrays, so use a conservative bound.
    return 4*(n*(dx+8*dy)+3*dx*dx+4*dx*dy)+256*MIB


@torch.no_grad()
def _scores_cuda(vx,vy,mu_x,mu_y,evecs,evals,qt_mxy,mean_eig,device):
    # Evaluate in the eigenbasis: (Xc Q) diag(inv) (Q^T Mxy).
    # This is algebraically identical to the reference ridge prediction.
    with ieee_fp32(device),torch.autocast(device_type="cuda",enabled=False):
        basis=(vx.detach().to("cpu",torch.float64)-mu_x).to(device,torch.float32) @ evecs.to(device,torch.float32)
        y=(vy.detach().to("cpu",torch.float64)-mu_y).to(device,torch.float32)
        qtm=qt_mxy.to(device,torch.float32)
        eigen=evals.to(device,torch.float32)
        denom=y.square().sum(dtype=torch.float64).clamp_min(_EPS)
        ynorm=y.norm(dim=-1).clamp_min(_EPS)
        scores=[]
        for alpha in ALPHAS:
            w=qtm/(eigen+alpha*mean_eig)[:,None]
            cos=torch.zeros((),device=device,dtype=torch.float64)
            mse=torch.zeros_like(cos)
            for start in range(0,len(y),4096):
                target=y[start:start+4096]
                pred=basis[start:start+4096]@w
                cos+=( (pred*target).sum(-1)/(pred.norm(dim=-1).clamp_min(_EPS)*ynorm[start:start+4096]) ).sum(dtype=torch.float64)
                mse+=(pred-target).square().sum(dtype=torch.float64)
            scores.append(float((cos/len(y)-.1*mse/denom).item()))
        return scores


@torch.no_grad()
def ridge_cuda_pair(stats,*,val_x,val_y,normalized=True):
    """Return reference-format keys with an accelerated candidate sweep.

    CPU FP64 eigendecomposition and final matrix. Re-score best candidates
    exactly; if observed GPU scoring error is excessive, use the reference
    solver. The fast sweep is not bit-identical to a full FP64 sweep.
    """
    if val_x is None or val_y is None or not len(val_x):
        return None
    device=cuda_budget(validation_budget(len(val_x),stats.d_x,stats.d_y))
    if device is None:
        return None
    mx,my,xx,xy,yy=stats.centered()
    eigen,q=torch.linalg.eigh(xx)
    eigen=eigen.clamp_min(0)
    mean_eig=float(eigen.mean().clamp_min(_EPS))
    qt=q.T@xy
    try:
        scores=_scores_cuda(val_x,val_y,mx,my,q,eigen,qt,mean_eig,device)
    except torch.OutOfMemoryError:
        return None
    if not all(math.isfinite(s) for s in scores):
        return None
    # Check the best candidate and all candidates close to it in FP64.
    # If measured score drift exceeds the shortlist margin, abandon the
    # accelerated selection entirely (caller runs full reference sweep).
    order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
    shortlist=sorted(set(order[:2]) | {i for i,s in enumerate(scores) if scores[order[0]]-s<=2e-4})
    vx=val_x.detach().to("cpu",torch.float64)-mx
    vy=val_y.detach().to("cpu",torch.float64)-my
    ynorm=vy.norm(dim=-1).clamp_min(_EPS)
    energy=vy.square().sum().clamp_min(_EPS)
    best=-float("inf")
    best_a=None
    best_alpha=None
    for i in shortlist:
        a=q@((1/(eigen+ALPHAS[i]*mean_eig))[:,None]*qt)
        pred=vx@a
        score=float(((pred*vy).sum(-1)/(pred.norm(dim=-1).clamp_min(_EPS)*ynorm)).mean()-.1*(pred-vy).square().sum()/energy)
        if not math.isfinite(score) or abs(score-scores[i])>1e-4:
            print("[fit] CUDA ridge score parity failed; using full CPU sweep",flush=True)
            return None
        if score>best:
            best,best_a,best_alpha=score,a,ALPHAS[i]
    def key(matrix,scale,method):
        return PlatoKey(weight=matrix.T.contiguous().float(),mu_x=mx.float(),mu_y=my.float(),
                        meta=_base_meta(stats,None,method=method,scale=scale,ridge_alpha=best_alpha),
                        scale=scale,source_token_rms=stats.source_token_rms,target_token_rms=stats.target_token_rms)
    plain=key(best_a,1.,"ridge")
    if not normalized:
        return plain,None
    pred_energy=float(((xx@best_a)*best_a).sum().clamp_min(_EPS))
    scale=math.sqrt(float(torch.trace(yy).clamp_min(_EPS))/pred_energy)
    return plain,key(best_a*scale,scale,"ridge_norm")


def evaluate_auto(key,vx,vy):
    device=cuda_budget(validation_budget(len(vx),key.d_source,key.d_target))
    if device is not None:
        try:
            with ieee_fp32(device),torch.autocast(device_type="cuda",enabled=False):
                result=evaluate_key(key,vx,vy,device=device)
            if all(math.isfinite(v) for v in vars(result).values()):
                return result
        except torch.OutOfMemoryError:
            pass
    return evaluate_key(key,vx,vy)
