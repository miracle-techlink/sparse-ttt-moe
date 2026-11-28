"""Serial correctness-first second VJP of shared gated prediction/loss.

All CUDA code is uncompiled/unverified. Supports a single further VJP;
third-order CUDA derivatives are intentionally rejected.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F


def _forward(ex,gate,head,bias,target,valid,dp,dl):
    merged=(ex*gate[...,None]).sum(1)
    pred=F.linear(merged,head,bias)
    safe=torch.where(valid[:,None],target.detach(),torch.zeros_like(target))
    r=torch.where(valid[:,None],pred-safe,torch.zeros_like(pred))
    safe_dl=torch.where(valid,dl,torch.zeros_like(dl))
    s=dp+safe_dl[:,None]*r/head.shape[0]
    u=s@head
    return u[:,None,:]*gate[...,None],(u[:,None,:]*ex).sum(-1),s.T@merged,s.sum(0)


def _second(ex,gate,head,bias,target,valid,dp,dl,ue,ug,uh,ub):
    P=head.shape[0]
    m=(ex*gate[...,None]).sum(1)
    pred=F.linear(m,head,bias)
    safe=torch.where(valid[:,None],target.detach(),torch.zeros_like(target))
    r=torch.where(valid[:,None],pred-safe,torch.zeros_like(pred))
    safe_dl=torch.where(valid,dl,torch.zeros_like(dl))
    s=dp+safe_dl[:,None]*r/P
    u=s@head
    du=(ue*gate[...,None]+ug[...,None]*ex).sum(1)
    ds=m@uh.T+ub+du@head.T
    dm=s@uh
    safe_ds=torch.where(valid[:,None],ds,torch.zeros_like(ds))
    dy=safe_ds*safe_dl[:,None]/P
    dh=s.T@du+dy.T@m
    dm=dm+dy@head
    de=ug[...,None]*u[:,None,:]+gate[...,None]*dm[:,None,:]
    dg=(ue*u[:,None,:]+ex*dm[:,None,:]).sum(-1)
    db=dy.sum(0)
    ddl=(safe_ds*r).sum(-1)/P
    return de,dg,dh,db,ds,ddl


@lru_cache(maxsize=128)
def _build(B,K,D,P,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    @tilelang.jit(out_idx=[11,12,13,14,15,16],target='cuda')
    def make():
        @T.prim_func
        def main(ex:T.Tensor((B,K,D),T.float32),gate:T.Tensor((B,K),T.float32),
                 head:T.Tensor((P,D),T.float32),bias:T.Tensor((P,),T.float32),
                 tv:T.Tensor((B,P+1),T.float32),dp:T.Tensor((B,P),T.float32),
                 dl:T.Tensor((B,),T.float32),ue:T.Tensor((B,K,D),T.float32),
                 ug:T.Tensor((B,K),T.float32),uh:T.Tensor((P,D),T.float32),
                 ub:T.Tensor((P,),T.float32),de:T.Tensor((B,K,D),T.float32),
                 dg:T.Tensor((B,K),T.float32),dhead:T.Tensor((P,D),T.float32),
                 db:T.Tensor((P,),T.float32),ddp:T.Tensor((B,P),T.float32),
                 ddl:T.Tensor((B,),T.float32)):
            with T.Kernel(1,threads=32):
                m=T.alloc_local((D,),T.float32); u=T.alloc_local((D,),T.float32)
                du=T.alloc_local((D,),T.float32); dm=T.alloc_local((D,),T.float32)
                r=T.alloc_local((P,),T.float32); s=T.alloc_local((P,),T.float32)
                ds=T.alloc_local((P,),T.float32); dy=T.alloc_local((P,),T.float32)
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    for p in T.serial(P):
                        db[p]=0.
                        for d in T.serial(D): dhead[p,d]=0.
                    for b in T.serial(B):
                        for d in T.serial(D):
                            m[d]=0.;du[d]=0.
                            for e in T.serial(K):
                                m[d]+=gate[b,e]*ex[b,e,d]
                                du[d]+=ue[b,e,d]*gate[b,e]+ug[b,e]*ex[b,e,d]
                        for p in T.serial(P):
                            acc[0]=bias[p]
                            for d in T.serial(D): acc[0]+=head[p,d]*m[d]
                            r[p]=0.
                            if tv[b,P]>0.5: r[p]=acc[0]-tv[b,p]
                            s[p]=dp[b,p]
                            if tv[b,P]>0.5: s[p]+=dl[b]*r[p]/P
                        for d in T.serial(D):
                            u[d]=0.;dm[d]=0.
                            for p in T.serial(P):
                                u[d]+=s[p]*head[p,d]
                                dm[d]+=s[p]*uh[p,d]
                        ddl[b]=0.
                        for p in T.serial(P):
                            ds[p]=ub[p]
                            for d in T.serial(D): ds[p]+=m[d]*uh[p,d]+du[d]*head[p,d]
                            ddp[b,p]=ds[p]
                            if tv[b,P]>0.5: ddl[b]+=ds[p]*r[p]/P
                            dy[p]=0.
                            if tv[b,P]>0.5: dy[p]=ds[p]*dl[b]/P
                            db[p]+=dy[p]
                            for d in T.serial(D): dhead[p,d]+=s[p]*du[d]+dy[p]*m[d]
                        for d in T.serial(D):
                            for p in T.serial(P): dm[d]+=dy[p]*head[p,d]
                        for e in T.serial(K):
                            dg[b,e]=0.
                            for d in T.serial(D):
                                de[b,e,d]=ug[b,e]*u[d]+gate[b,e]*dm[d]
                                dg[b,e]+=ue[b,e,d]*u[d]+ex[b,e,d]*dm[d]
        return main
    return make()


class GatedVjp(torch.autograd.Function):
    @staticmethod
    def forward(ctx,ex,gate,head,bias,target,valid,dp,dl,backend):
        ctx.save_for_backward(ex,gate,head,bias,target,valid,dp,dl);ctx.backend=backend
        if backend=='emulated': return _forward(ex,gate,head,bias,target,valid,dp,dl)
        from .vjp_kernels import gated_loss_vjp
        # TileLang multi-output calls return lists; autograd requires a tuple.
        return tuple(gated_loss_vjp(ex,gate,head,bias,target,valid,dp,dl))

    @staticmethod
    def backward(ctx,ue,ug,uh,ub):
        ex,gate,head,bias,target,valid,dp,dl=ctx.saved_tensors
        if ue is None: ue=torch.zeros_like(ex)
        if ug is None: ug=torch.zeros_like(gate)
        if uh is None: uh=torch.zeros_like(head)
        if ub is None: ub=torch.zeros_like(bias)
        if ctx.backend=='emulated':
            de,dg,dh,db,ddp,ddl=_second(ex,gate,head,bias,target,valid,dp,dl,ue,ug,uh,ub)
        else:
            if torch.is_grad_enabled(): raise NotImplementedError('TileLang gated loss third-order VJP not implemented')
            B,K,D=ex.shape;P=head.shape[0]
            from .packing_kernel import pack_target_valid
            tv=pack_target_valid(target,valid,backend='tilelang')
            with torch.cuda.device(ex.device):
                cap=torch.cuda.get_device_capability(ex.device)
                index=ex.device.index if ex.device.index is not None else torch.cuda.current_device()
                fn=_build(B,K,D,P,index,cap)
                de,dg,dh,db,ddp,ddl=fn(*(z.contiguous() for z in (ex,gate,head,bias,tv,dp,dl,ue,ug,uh,ub)))
        return de,dg,dh,db,None,None,ddp,ddl,None
