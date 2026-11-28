"""Experimental inference-only two-kernel token-routed TTT read.

The first kernel is the existing direct-bank hidden read.  The second computes
all routed output coordinates and performs the weighted merge in one launch.
This is an independent candidate; it is not registered as a training operator.
"""
from functools import lru_cache
import torch
from .token_routed_read import _build_hidden


@lru_cache(maxsize=128)
def _build_output_merge(batch,tokens,experts,k,d,h,idx_name,gate_name,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    itype={'int32':T.int32,'int64':T.int64}[idx_name]
    gtype={'float32':T.float32,'bfloat16':T.bfloat16}[gate_name]
    block=128
    @tilelang.jit(out_idx=[4],target='cuda')
    def make():
        @T.prim_func
        def main(hidden:T.Tensor((batch,tokens,k,h),T.bfloat16),
                 idx:T.Tensor((batch,tokens,k),itype),
                 w:T.Tensor((batch,experts,h,d),T.float32),
                 gates:T.Tensor((batch,tokens,k),gtype),
                 out:T.Tensor((batch,tokens,d),T.float32)):
            with T.Kernel(batch*tokens,(d+block-1)//block,threads=128) as (row,tile):
                b=row//tokens
                t=row%tokens
                dot=T.alloc_local((1,),T.float32)
                merged=T.alloc_local((1,),T.float32)
                for j in T.Parallel(block):
                    col=tile*block+j
                    if col<d:
                        merged[0]=0.0
                        for r in T.serial(k):
                            expert=idx[b,t,r]
                            dot[0]=0.0
                            if expert>=0 and expert<experts:
                                for i in T.serial(h):
                                    a=T.cast(hidden[b,t,r,i],T.float32)
                                    wt=T.cast(T.cast(w[b,expert,i,col],T.bfloat16),T.float32)
                                    dot[0]+=a*wt
                            # The unfused path stores each expert result in
                            # BF16 before promotion and gate multiplication.
                            rounded=T.cast(T.cast(dot[0],T.bfloat16),T.float32)
                            merged[0]+=rounded*T.cast(gates[b,t,r],T.float32)
                        out[b,t,col]=merged[0]
        return main
    return make()


def token_routed_read_fused(q,indices,gates,w1,w2,*,trusted_route=False):
    """Read TTT experts without materializing weights or expert outputs.

    Invalid indices are masked even for trusted callers; the public untrusted
    path additionally enqueues a device bounds assertion. `trusted_route=True`
    is only for private, same-stream top-k over the same expert domain.
    No state writes, feedback update, backward, or CPU fallback is provided.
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
    if b*t*k>2147483647 or b*t>2147483647 or (max(d,h)+127)//128>65535:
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
        return _build_output_merge(b,t,e,k,d,h,name(indices),name(gates),dev,cap)(hidden,indices,w2,gates)
