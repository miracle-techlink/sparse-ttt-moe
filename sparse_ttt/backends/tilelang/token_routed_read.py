"""Experimental inference-only per-token routed read, without gathered weights.

Correctness and speed MUST be established on the target GPU; this is a naive
SIMT candidate, not a tensor-core or production implementation. Each session
owns one bank [B,E,...], shared across all its tokens. Feedback is outside this
API. Routes supplied by untrusted callers must be range-validated; the optional
trusted path is ONLY for private routes produced by top-k in the same stream.

Mixed precision follows LingBot's token_read: cast q/W to BF16, accumulate
FP32, round the first product to BF16, tanh in FP32, cast to BF16, then the
second product (FP32 accumulation) is rounded to BF16 before FP32 gate/reduce.
The scalar accumulation order may differ from tensor-core GEMM; comparisons
must use documented tolerances. No training or meta-gradient support.
"""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _build_hidden(batch,tokens,experts,k,d,h,q_name,idx_name,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    qdtype={'float32':T.float32,'bfloat16':T.bfloat16}[q_name]
    itype={'int32':T.int32,'int64':T.int64}[idx_name]
    routes=batch*tokens*k
    block=128
    @tilelang.jit(out_idx=[3],target='cuda')
    def make():
        @T.prim_func
        def main(q:T.Tensor((batch,tokens,d),qdtype),
                 idx:T.Tensor((batch,tokens,k),itype),
                 w:T.Tensor((batch,experts,d,h),T.float32),
                 hidden:T.Tensor((batch,tokens,k,h),T.bfloat16)):
            with T.Kernel(routes,(h+block-1)//block,threads=128) as (route,tile):
                b=route//(tokens*k)
                t=(route//k)%tokens
                r=route%k
                expert=idx[b,t,r]
                acc=T.alloc_local((1,),T.float32)
                for j in T.Parallel(block):
                    col=tile*block+j
                    if col<h:
                        acc[0]=0.0
                        if expert>=0 and expert<experts:
                            for i in T.serial(d):
                                a=T.cast(T.cast(q[b,t,i],T.bfloat16),T.float32)
                                wt=T.cast(T.cast(w[b,expert,i,col],T.bfloat16),T.float32)
                                acc[0]+=a*wt
                        rounded=T.cast(T.cast(acc[0],T.bfloat16),T.float32)
                        hidden[b,t,r,col]=T.cast(T.tanh(rounded),T.bfloat16)
        return main
    return make()


@lru_cache(maxsize=128)
def _build_output(batch,tokens,experts,k,d,h,idx_name,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    itype={'int32':T.int32,'int64':T.int64}[idx_name]
    routes=batch*tokens*k
    block=128
    @tilelang.jit(out_idx=[3],target='cuda')
    def make():
        @T.prim_func
        def main(hidden:T.Tensor((batch,tokens,k,h),T.bfloat16),
                 idx:T.Tensor((batch,tokens,k),itype),
                 w:T.Tensor((batch,experts,h,d),T.float32),
                 y:T.Tensor((batch,tokens,k,d),T.bfloat16)):
            with T.Kernel(routes,(d+block-1)//block,threads=128) as (route,tile):
                b=route//(tokens*k)
                t=(route//k)%tokens
                r=route%k
                expert=idx[b,t,r]
                acc=T.alloc_local((1,),T.float32)
                for j in T.Parallel(block):
                    col=tile*block+j
                    if col<d:
                        acc[0]=0.0
                        if expert>=0 and expert<experts:
                            for i in T.serial(h):
                                a=T.cast(hidden[b,t,r,i],T.float32)
                                wt=T.cast(T.cast(w[b,expert,i,col],T.bfloat16),T.float32)
                                acc[0]+=a*wt
                        y[b,t,r,col]=T.cast(acc[0],T.bfloat16)
        return main
    return make()


@lru_cache(maxsize=128)
def _build_merge(batch,tokens,k,d,gate_name,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    gtype={'float32':T.float32,'bfloat16':T.bfloat16}[gate_name]
    n=batch*tokens*d
    block=128
    @tilelang.jit(out_idx=[2],target='cuda')
    def make():
        @T.prim_func
        def main(y:T.Tensor((batch,tokens,k,d),T.bfloat16),
                 gates:T.Tensor((batch,tokens,k),gtype),
                 out:T.Tensor((batch,tokens,d),T.float32)):
            with T.Kernel((n+block-1)//block,threads=128) as tile:
                acc=T.alloc_local((1,),T.float32)
                for j in T.Parallel(block):
                    x=tile*block+j
                    if x<n:
                        b=x//(tokens*d)
                        t=(x//d)%tokens
                        col=x%d
                        acc[0]=0.0
                        for r in T.serial(k):
                            acc[0]+=T.cast(y[b,t,r,col],T.float32)*T.cast(gates[b,t,r],T.float32)
                        out[b,t,col]=acc[0]
        return main
    return make()


def token_routed_read(q,indices,gates,w1,w2,*,trusted_route=False):
    """Inference-only direct bank read; callers preserve bank snapshot lifetime.

    Inputs: q[B,T,D] FP32/BF16, indices[B,T,K] int32/int64,
    gates[B,T,K] FP32/BF16, w1[B,E,D,H]/w2[B,E,H,D] FP32 contiguous.
    Output [B,T,D] FP32. `trusted_route=True` removes bounds checks only when
    indices are produced by a same-stream top-k over the SAME E experts; never
    use for external routes. Default validates asynchronously on the GPU.
    Out-of-range routes are also masked inside the kernels to prevent out-of-
    bounds reads; trusted_route still requires a valid internal top-k route.
    A failing async assertion may invalidate the CUDA context. No negative
    index wrapping, implicit CPU fallback, mutation or autograd.
    """
    tensors=(q,indices,gates,w1,w2)
    if not all(isinstance(x,torch.Tensor) for x in tensors): raise TypeError('tensor inputs required')
    if q.ndim!=3 or indices.ndim!=3 or gates.shape!=indices.shape or w1.ndim!=4 or w2.ndim!=4:
        raise ValueError('invalid rank or shape')
    b,t,d=q.shape; ib,it,k=indices.shape; wb,e,wd,h=w1.shape
    if min(b,t,d,k,e,h)<1 or (ib,it)!=(b,t) or (wb,wd)!=(b,d) or w2.shape!=(b,e,h,d) or k>e:
        raise ValueError('incompatible routed-read dimensions')
    if q.device.type!='cuda' or any(x.device!=q.device for x in tensors): raise ValueError('all inputs must be on one CUDA device')
    if q.dtype not in (torch.float32,torch.bfloat16) or gates.dtype not in (torch.float32,torch.bfloat16): raise ValueError('query/gates require FP32 or BF16')
    if w1.dtype!=torch.float32 or w2.dtype!=torch.float32 or indices.dtype not in (torch.int32,torch.int64): raise ValueError('state must be FP32 and routes int32/int64')
    if not w1.is_contiguous() or not w2.is_contiguous(): raise ValueError('state banks must be contiguous')
    if b*t*k>2147483647 or (max(d,h)+127)//128>65535:
        raise ValueError('candidate exceeds CUDA launch-grid limits')
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q,gates,w1,w2)):
        raise RuntimeError('inference-only candidate has no autograd support')
    if not isinstance(trusted_route,bool): raise TypeError('trusted_route must be bool')
    q=q.contiguous();indices=indices.contiguous();gates=gates.contiguous()
    with torch.cuda.device(q.device):
        cap=torch.cuda.get_device_capability(q.device)
        if cap<(8,0): raise RuntimeError('requires SM80 or newer')
        dev=q.device.index if q.device.index is not None else torch.cuda.current_device()
        if not trusted_route:
            torch._assert_async(((indices>=0)&(indices<e)).all(),'route index out of bounds')
        name=lambda x: str(x.dtype).split('.')[-1]
        hidden=_build_hidden(b,t,e,k,d,h,name(q),name(indices),dev,cap)(q,indices,w1)
        output=_build_output(b,t,e,k,d,h,name(indices),dev,cap)(hidden,indices,w2)
        return _build_merge(b,t,k,d,name(gates),dev,cap)(output,gates)
