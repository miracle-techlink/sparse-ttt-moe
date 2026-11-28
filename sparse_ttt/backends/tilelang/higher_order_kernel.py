"""Candidate differentiable tanh VJP and its CUDA TileLang second VJP.

Only this stage's second VJP is implemented; it does not imply whole-layer
higher-order support. CUDA lowering, accuracy and performance are unverified.
"""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _build(n, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for tanh higher-order VJP') from exc
    block=256
    @tilelang.jit(out_idx=[5,6,7,8], target='cuda')
    def make():
        @T.prim_func
        def main(h:T.Tensor((n,),T.float32), s:T.Tensor((n,),T.float32),
                 dh:T.Tensor((n,),T.float32), ds:T.Tensor((n,),T.float32),
                 up:T.Tensor((n,),T.float32), oh:T.Tensor((n,),T.float32),
                 os:T.Tensor((n,),T.float32), odh:T.Tensor((n,),T.float32),
                 ods:T.Tensor((n,),T.float32)):
            with T.Kernel((n+block-1)//block,threads=128) as bx:
                for i in T.Parallel(block):
                    j=bx*block+i
                    if j<n:
                        oh[j]=-2.0*ds[j]*s[j]*up[j]
                        os[j]=(dh[j]-2.0*h[j]*ds[j])*up[j]
                        odh[j]=s[j]*up[j]
                        ods[j]=-2.0*h[j]*s[j]*up[j]
        return main
    return make()


class TanhVjp(torch.autograd.Function):
    """VJP for (tanh(x), 1-tanh(x)^2) with one further VJP."""
    @staticmethod
    def forward(ctx,h,s,dh,ds,backend):
        ctx.save_for_backward(h,s,dh,ds)
        ctx.backend=backend
        if backend=='emulated':
            return (dh-2*h*ds)*s
        if backend!='tilelang' or h.device.type!='cuda' or h.dtype!=torch.float32:
            raise ValueError('tanh VJP requires CUDA FP32 tilelang or CPU emulated')
        from .vjp_kernels import tanh_vjp
        return tanh_vjp(h,s,dh,ds)

    @staticmethod
    def backward(ctx, up):
        h,s,dh,ds=ctx.saved_tensors
        if ctx.backend=='emulated':
            return (-2*ds*s*up,(dh-2*h*ds)*up,s*up,-2*h*s*up,None)
        if torch.is_grad_enabled():
            raise NotImplementedError('TileLang tanh third-order VJP is not implemented')
        with torch.cuda.device(h.device):
            cap=torch.cuda.get_device_capability(h.device)
            if cap<(8,0): raise RuntimeError('candidate tanh second VJP requires SM80+')
            idx=h.device.index if h.device.index is not None else torch.cuda.current_device()
            outs=_build(h.numel(),idx,cap)(*(x.contiguous().view(-1) for x in (h,s,dh,ds,up)))
        return (*(x.reshape_as(h) for x in outs),None)


@lru_cache(maxsize=128)
def _build_state_second(n1,n2,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    block=256
    @tilelang.jit(out_idx=[8,9,10,11],target='cuda')
    def vectors():
        @T.prim_func
        def main(d1:T.Tensor((n1,),T.float32),g1:T.Tensor((n1,),T.float32),
                 d2:T.Tensor((n2,),T.float32),g2:T.Tensor((n2,),T.float32),
                 lr:T.Tensor((1,),T.float32),u1:T.Tensor((n1,),T.float32),
                 u2:T.Tensor((n2,),T.float32),ul:T.Tensor((1,),T.float32),
                 od1:T.Tensor((n1,),T.float32),og1:T.Tensor((n1,),T.float32),
                 od2:T.Tensor((n2,),T.float32),og2:T.Tensor((n2,),T.float32)):
            with T.Kernel((max(n1,n2)+block-1)//block,threads=128) as bx:
                for i in T.Parallel(block):
                    j=bx*block+i
                    if j<n1:
                        od1[j]=-lr[0]*u1[j]-ul[0]*g1[j]
                        og1[j]=-ul[0]*d1[j]
                    if j<n2:
                        od2[j]=-lr[0]*u2[j]-ul[0]*g2[j]
                        og2[j]=-ul[0]*d2[j]
        return main
    @tilelang.jit(out_idx=[4],target='cuda')
    def reduction():
        @T.prim_func
        def main(d1:T.Tensor((n1,),T.float32),d2:T.Tensor((n2,),T.float32),
                 u1:T.Tensor((n1,),T.float32),u2:T.Tensor((n2,),T.float32),
                 out:T.Tensor((1,),T.float32)):
            with T.Kernel(1,threads=32):
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    acc[0]=0.
                    for i in T.serial(n1): acc[0]-=u1[i]*d1[i]
                    for i in T.serial(n2): acc[0]-=u2[i]*d2[i]
                    out[0]=acc[0]
        return main
    return vectors(),reduction()


class StateVjp(torch.autograd.Function):
    """Differentiable VJP of w_new=w-lr*g; supports one more CUDA VJP."""
    @staticmethod
    def forward(ctx,d1,g1,d2,g2,lr,backend,need_lr):
        ctx.save_for_backward(d1,g1,d2,g2,lr)
        ctx.backend=backend
        if backend=='emulated':
            return -lr*d1,-lr*d2,-((d1*g1).sum()+(d2*g2).sum()).reshape_as(lr)
        if backend!='tilelang' or d1.device.type!='cuda' or d1.dtype!=torch.float32:
            raise ValueError('state VJP requires CUDA FP32 tilelang or CPU emulated')
        from .vjp_kernels import state_vjp
        a,b,c=state_vjp(d1,g1,d2,g2,lr,need_lr)
        return a,b,c if c is not None else torch.zeros_like(lr)

    @staticmethod
    def backward(ctx,u1,u2,ul):
        d1,g1,d2,g2,lr=ctx.saved_tensors
        if u1 is None: u1=torch.zeros_like(d1)
        if u2 is None: u2=torch.zeros_like(d2)
        if ul is None: ul=torch.zeros_like(lr)
        if ctx.backend=='emulated':
            return -lr*u1-ul*g1,-ul*d1,-lr*u2-ul*g2,-ul*d2,-((u1*d1).sum()+(u2*d2).sum()).reshape_as(lr),None,None
        if torch.is_grad_enabled():
            raise NotImplementedError('TileLang state third-order VJP is not implemented')
        with torch.cuda.device(d1.device):
            cap=torch.cuda.get_device_capability(d1.device)
            if cap<(8,0): raise RuntimeError('candidate state second VJP requires SM80+')
            idx=d1.device.index if d1.device.index is not None else torch.cuda.current_device()
            vectors,red=_build_state_second(d1.numel(),d2.numel(),idx,cap)
            a,b,c,d=(x.contiguous().view(-1) for x in (d1,g1,d2,g2))
            x,y=u1.contiguous().view(-1),u2.contiguous().view(-1)
            outs=vectors(a,b,c,d,lr.contiguous().view(1),x,y,ul.contiguous().view(1))
            dlr=red(a,c,x,y).reshape_as(lr)
        return outs[0].reshape_as(d1),outs[1].reshape_as(g1),outs[2].reshape_as(d2),outs[3].reshape_as(g2),dlr,None,None
