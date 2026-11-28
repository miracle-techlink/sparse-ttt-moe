"""Correctness-first FP32 TileLang VJPs for a single outer backward.

These kernels are candidates only: they have not been compiled or run on
A100. Their serial reductions are intentionally simple and may be slow.
The Python wrappers accept contiguous copies, whose cost belongs in profiling.
They are not themselves registered as differentiable operators: callers must
use a differentiable reference when create_graph=True for further derivatives.
"""
from functools import lru_cache
import torch


def _cuda_key(t):
    if t.device.type != 'cuda' or t.dtype != torch.float32:
        raise ValueError('TileLang VJP requires CUDA FP32 tensors')
    cap = torch.cuda.get_device_capability(t.device)
    if cap < (8, 0):
        raise RuntimeError('TileLang VJP candidate requires SM80 or newer')
    idx = t.device.index if t.device.index is not None else torch.cuda.current_device()
    return idx, cap


@lru_cache(maxsize=128)
def _elementwise(n, mode, idx, cap):
    del idx, cap
    import tilelang
    import tilelang.language as T
    block = 256
    if mode == 'tanh':
        @tilelang.jit(out_idx=[4], target='cuda')
        def make():
            @T.prim_func
            def main(h:T.Tensor((n,),T.float32), s:T.Tensor((n,),T.float32),
                     dh:T.Tensor((n,),T.float32), ds:T.Tensor((n,),T.float32),
                     out:T.Tensor((n,),T.float32)):
                with T.Kernel((n+block-1)//block,threads=128) as bx:
                    for i in T.Parallel(block):
                        j=bx*block+i
                        if j<n:
                            out[j]=(dh[j]-2.0*h[j]*ds[j])*s[j]
            return main
        return make()
    if mode == 'product':
        @tilelang.jit(out_idx=[3,4],target='cuda')
        def make():
            @T.prim_func
            def main(a:T.Tensor((n,),T.float32), b:T.Tensor((n,),T.float32),
                     d:T.Tensor((n,),T.float32), da:T.Tensor((n,),T.float32),
                     db:T.Tensor((n,),T.float32)):
                with T.Kernel((n+block-1)//block,threads=128) as bx:
                    for i in T.Parallel(block):
                        j=bx*block+i
                        if j<n:
                            da[j]=d[j]*b[j]
                            db[j]=d[j]*a[j]
            return main
        return make()
    raise ValueError('unknown pointwise VJP mode')


def tanh_vjp(h,s,dh,ds):
    with torch.cuda.device(h.device):
        idx,cap=_cuda_key(h)
        out=_elementwise(h.numel(),'tanh',idx,cap)(*(x.contiguous().view(-1) for x in (h,s,dh,ds)))
    return out.reshape_as(h)


def product_vjp(a,b,d):
    with torch.cuda.device(a.device):
        idx,cap=_cuda_key(a)
        da,db=_elementwise(a.numel(),'product',idx,cap)(*(x.contiguous().view(-1) for x in (a,b,d)))
    return da.reshape_as(a),db.reshape_as(b)


@lru_cache(maxsize=128)
def _state_vjp(n1,n2,idx,cap):
    del idx,cap
    import tilelang
    import tilelang.language as T
    block=256
    @tilelang.jit(out_idx=[3,4],target='cuda')
    def make_vector():
        @T.prim_func
        def main(d1:T.Tensor((n1,),T.float32), d2:T.Tensor((n2,),T.float32),
                 lr:T.Tensor((1,),T.float32), dg1:T.Tensor((n1,),T.float32),
                 dg2:T.Tensor((n2,),T.float32)):
            with T.Kernel((max(n1,n2)+block-1)//block,threads=128) as bx:
                for i in T.Parallel(block):
                    j=bx*block+i
                    if j<n1: dg1[j]=-lr[0]*d1[j]
                    if j<n2: dg2[j]=-lr[0]*d2[j]
        return main
    @tilelang.jit(out_idx=[4],target='cuda')
    def make_lr():
        @T.prim_func
        def main(d1:T.Tensor((n1,),T.float32), g1:T.Tensor((n1,),T.float32),
                 d2:T.Tensor((n2,),T.float32), g2:T.Tensor((n2,),T.float32),
                 out:T.Tensor((1,),T.float32)):
            with T.Kernel(1,threads=32):
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    acc[0]=0.0
                    for i in T.serial(n1): acc[0]-=d1[i]*g1[i]
                    for i in T.serial(n2): acc[0]-=d2[i]*g2[i]
                    out[0]=acc[0]
        return main
    return make_vector(),make_lr()


def state_vjp(d1,g1,d2,g2,lr,need_lr=True):
    with torch.cuda.device(d1.device):
        idx,cap=_cuda_key(d1)
        vector,red=_state_vjp(d1.numel(),d2.numel(),idx,cap)
        d1f,g1f,d2f,g2f=(x.contiguous().view(-1) for x in (d1,g1,d2,g2))
        dg1,dg2=vector(d1f,d2f,lr.contiguous().view(1))
        dlr=red(d1f,g1f,d2f,g2f).reshape_as(lr) if need_lr else None
    return dg1.reshape_as(g1),dg2.reshape_as(g2),dlr


@lru_cache(maxsize=128)
def _gated_vjp(B,K,D,P,idx,cap):
    del idx,cap
    import tilelang
    import tilelang.language as T
    @tilelang.jit(out_idx=[7,8,9,10],target='cuda')
    def make():
        @T.prim_func
        def main(ex:T.Tensor((B,K,D),T.float32), gate:T.Tensor((B,K),T.float32),
                 head:T.Tensor((P,D),T.float32), bias:T.Tensor((P,),T.float32),
                 tv:T.Tensor((B,P+1),T.float32), dp_in:T.Tensor((B,P),T.float32),
                 dl:T.Tensor((B,),T.float32), de:T.Tensor((B,K,D),T.float32),
                 dg:T.Tensor((B,K),T.float32), dh:T.Tensor((P,D),T.float32),
                 db:T.Tensor((P,),T.float32)):
            with T.Kernel(1,threads=32):
                merged=T.alloc_local((D,),T.float32)
                gmerged=T.alloc_local((D,),T.float32)
                predgrad=T.alloc_local((P,),T.float32)
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    for p in T.serial(P):
                        db[p]=0.0
                        for d in T.serial(D): dh[p,d]=0.0
                    for b in T.serial(B):
                        for d in T.serial(D):
                            merged[d]=0.0
                            for e in T.serial(K): merged[d]+=gate[b,e]*ex[b,e,d]
                        for p in T.serial(P):
                            acc[0]=bias[p]
                            for d in T.serial(D): acc[0]+=head[p,d]*merged[d]
                            predgrad[p]=dp_in[b,p]
                            if tv[b,P]>0.5:
                                predgrad[p]+=dl[b]*(acc[0]-tv[b,p])/P
                            db[p]+=predgrad[p]
                            for d in T.serial(D): dh[p,d]+=predgrad[p]*merged[d]
                        for d in T.serial(D):
                            gmerged[d]=0.0
                            for p in T.serial(P): gmerged[d]+=predgrad[p]*head[p,d]
                        for e in T.serial(K):
                            acc[0]=0.0
                            for d in T.serial(D):
                                de[b,e,d]=gmerged[d]*gate[b,e]
                                acc[0]+=gmerged[d]*ex[b,e,d]
                            dg[b,e]=acc[0]
        return main
    return make()


def gated_loss_vjp(ex,gate,head,bias,target,valid,grad_pred,grad_loss):
    B,K,D=ex.shape; P=head.shape[0]
    from .packing_kernel import pack_target_valid
    tv=pack_target_valid(target,valid,backend='tilelang')
    with torch.cuda.device(ex.device):
        idx,cap=_cuda_key(ex)
        return _gated_vjp(B,K,D,P,idx,cap)(*(x.contiguous() for x in
                   (ex,gate,head,bias,tv,grad_pred,grad_loss)))


@lru_cache(maxsize=128)
def _backprojection_vjp(B,K,D,P,idx,cap):
    del idx,cap
    import tilelang
    import tilelang.language as T
    @tilelang.jit(out_idx=[5,6,7],target='cuda')
    def make():
        @T.prim_func
        def main(pred:T.Tensor((B,P),T.float32), head:T.Tensor((P,D),T.float32),
                 gate:T.Tensor((B,K),T.float32), tv:T.Tensor((B,P+1),T.float32),
                 dout:T.Tensor((B,K,D),T.float32), dp:T.Tensor((B,P),T.float32),
                 dh:T.Tensor((P,D),T.float32), dg:T.Tensor((B,K),T.float32)):
            with T.Kernel(1,threads=32):
                residual=T.alloc_local((P,),T.float32)
                u=T.alloc_local((D,),T.float32)
                du=T.alloc_local((D,),T.float32)
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    for p in T.serial(P):
                        for d in T.serial(D): dh[p,d]=0.0
                    for b in T.serial(B):
                        for p in T.serial(P):
                            residual[p]=0.0
                            if tv[b,P]>0.5: residual[p]=(pred[b,p]-tv[b,p])/P
                        for d in T.serial(D):
                            u[d]=0.0
                            du[d]=0.0
                            for p in T.serial(P): u[d]+=residual[p]*head[p,d]
                            if tv[b,P]>0.5:
                                for e in T.serial(K): du[d]+=dout[b,e,d]*gate[b,e]
                        for e in T.serial(K):
                            acc[0]=0.0
                            for d in T.serial(D): acc[0]+=dout[b,e,d]*u[d]
                            dg[b,e]=acc[0]
                        for p in T.serial(P):
                            acc[0]=0.0
                            for d in T.serial(D):
                                acc[0]+=du[d]*head[p,d]/P
                                dh[p,d]+=residual[p]*du[d]
                            dp[b,p]=acc[0]
        return main
    return make()


def backprojection_vjp(pred,head,gate,target,valid,dout):
    B,P=pred.shape; K=gate.shape[1]; D=head.shape[1]
    from .packing_kernel import pack_target_valid, mask_session
    tv=pack_target_valid(target,valid,backend='tilelang')
    safe_gate=mask_session(gate,valid,backend='tilelang')
    safe_dout=mask_session(dout,valid,backend='tilelang')
    with torch.cuda.device(pred.device):
        idx,cap=_cuda_key(pred)
        return _backprojection_vjp(B,K,D,P,idx,cap)(*(x.contiguous() for x in
                   (pred,head,safe_gate,tv,safe_dout)))
