"""Native candidate expert read with TileLang forward/first VJP for merge.

Expert matmuls reuse routed_bmm. Activation uses tanh_and_slope. BF16/FP16
BMM1 output is promoted to state precision, passed through tanh and then cast
back to compute dtype before BMM2. The second BMM output is promoted before
weighted merge. This is the same explicit policy for eager/emulated/TileLang,
but is not guaranteed bitwise identical to prior BF16-tanh implementations.
No candidate has been compiled or tested on a CUDA GPU.
"""
from functools import lru_cache
import torch
from .autograd import routed_bmm
from .tanh_grad_kernel import tanh_and_slope
from .packing_kernel import cast_float


@lru_cache(maxsize=128)
def _build_forward(batch,k,width,device_index,capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as e:
        raise RuntimeError('TileLang required for expert merge') from e
    block=128
    @tilelang.jit(out_idx=[2],target='cuda')
    def make_kernel():
        @T.prim_func
        def main(y:T.Tensor((batch,k,width),T.float32),
                 gates:T.Tensor((batch,k),T.float32),
                 out:T.Tensor((batch,width),T.float32)):
            with T.Kernel(batch,(width+block-1)//block,threads=128) as (b,tile):
                acc=T.alloc_fragment((block,),T.float32)
                T.clear(acc)
                for e in T.serial(k):
                    for i in T.Parallel(block):
                        d=tile*block+i
                        if d<width:
                            acc[i]+=gates[b,e]*y[b,e,d]
                for i in T.Parallel(block):
                    d=tile*block+i
                    if d<width: out[b,d]=acc[i]
        return main
    return make_kernel()


@lru_cache(maxsize=128)
def _build_backward(batch,k,width,device_index,capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as e:
        raise RuntimeError('TileLang required for expert merge VJP') from e
    @tilelang.jit(out_idx=[3,4],target='cuda')
    def make_kernel():
        @T.prim_func
        def main(dout:T.Tensor((batch,width),T.float32),
                 y:T.Tensor((batch,k,width),T.float32),
                 gates:T.Tensor((batch,k),T.float32),
                 dy:T.Tensor((batch,k,width),T.float32),
                 dg:T.Tensor((batch,k),T.float32)):
            # Correctness-first: one CTA per session and expert, one active
            # thread traverses width. A real implementation needs tiling.
            with T.Kernel(batch,k,threads=32) as (b,e):
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    acc[0]=0.
                    for d in T.serial(width):
                        dy[b,e,d]=dout[b,d]*gates[b,e]
                        acc[0]+=dout[b,d]*y[b,e,d]
                    dg[b,e]=acc[0]
        return main
    return make_kernel()


@lru_cache(maxsize=128)
def _build_vjp2(batch,k,width,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    @tilelang.jit(out_idx=[5,6,7],target='cuda')
    def make_kernel():
        @T.prim_func
        def main(grad:T.Tensor((batch,width),T.float32),
                 y:T.Tensor((batch,k,width),T.float32),
                 gates:T.Tensor((batch,k),T.float32),
                 ddy:T.Tensor((batch,k,width),T.float32),
                 ddg:T.Tensor((batch,k),T.float32),
                 dgrad:T.Tensor((batch,width),T.float32),
                 dy:T.Tensor((batch,k,width),T.float32),
                 dg:T.Tensor((batch,k),T.float32)):
            with T.Kernel(batch,threads=32) as b:
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    for d in T.serial(width):
                        acc[0]=0.
                        for e in T.serial(k):
                            acc[0]+=ddy[b,e,d]*gates[b,e]+ddg[b,e]*y[b,e,d]
                            dy[b,e,d]=ddg[b,e]*grad[b,d]
                        dgrad[b,d]=acc[0]
                    for e in T.serial(k):
                        acc[0]=0.
                        for d in T.serial(width):
                            acc[0]+=ddy[b,e,d]*grad[b,d]
                        dg[b,e]=acc[0]
        return main
    return make_kernel()


class _MergeVjp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, y, gates, backend):
        ctx.save_for_backward(grad,y,gates)
        ctx.backend=backend
        if backend=='emulated':
            return grad[:,None,:]*gates[:,:,None], (grad[:,None,:]*y).sum(-1)
        with torch.cuda.device(y.device):
            cap=torch.cuda.get_device_capability(y.device)
            idx=y.device.index if y.device.index is not None else torch.cuda.current_device()
            return tuple(_build_backward(*y.shape,idx,cap)(grad.contiguous(),y.contiguous(),gates.contiguous()))

    @staticmethod
    def backward(ctx, ddy, ddg):
        grad,y,gates=ctx.saved_tensors
        if ddy is None: ddy=torch.zeros_like(y)
        if ddg is None: ddg=torch.zeros_like(gates)
        if ctx.backend=='tilelang':
            if torch.is_grad_enabled():
                raise NotImplementedError('TileLang expert merge third-order VJP is not implemented')
            with torch.cuda.device(y.device):
                cap=torch.cuda.get_device_capability(y.device)
                idx=y.device.index if y.device.index is not None else torch.cuda.current_device()
                dgrad,dy,dg=_build_vjp2(*y.shape,idx,cap)(
                    grad.contiguous(),y.contiguous(),gates.contiguous(),ddy.contiguous(),ddg.contiguous())
            return dgrad,dy,dg,None
        return (ddy*gates[:,:,None]).sum(1)+(ddg[:,:,None]*y).sum(1), \
               ddg[:,:,None]*grad[:,None,:], (ddy*grad[:,None,:]).sum(-1),None


class _Merge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,y,gates,backend):
        ctx.save_for_backward(y,gates)
        ctx.backend=backend
        if backend=='emulated': return (y*gates[:,:,None]).sum(1)
        with torch.cuda.device(y.device):
            cap=torch.cuda.get_device_capability(y.device)
            if cap<(8,0): raise RuntimeError('expert merge candidate requires SM80 or newer')
            idx=y.device.index if y.device.index is not None else torch.cuda.current_device()
            return _build_forward(*y.shape,idx,cap)(y.contiguous(),gates.contiguous())

    @staticmethod
    def backward(ctx,grad):
        y,gates=ctx.saved_tensors
        dy,dg=_MergeVjp.apply(grad,y,gates,ctx.backend)
        return dy,dg,None


def merge_experts(y,gates,*,backend='tilelang'):
    """Sum y[B,K,D] times gates[B,K], one independent session per row."""
    if y.ndim!=3 or gates.ndim!=2 or tuple(gates.shape)!=tuple(y.shape[:2]) or min(*y.shape)<1:
        raise ValueError('expected nonempty y[B,K,D], gates[B,K]')
    if not y.is_floating_point() or y.device!=gates.device or y.dtype!=gates.dtype:
        raise ValueError('expert output and gates must share real dtype/device')
    if backend=='eager': return (y*gates[:,:,None]).sum(1)
    if backend=='emulated':
        if y.device.type!='cpu': raise ValueError('emulated is CPU only')
        return _Merge.apply(y,gates,backend)
    if backend!='tilelang': raise ValueError('unknown backend')
    if y.device.type!='cuda' or y.dtype!=torch.float32:
        raise ValueError('TileLang merge requires CUDA FP32')
    return _Merge.apply(y,gates,backend)


def expert_read_native(query,w1,w2,gates,*,backend='tilelang',compute_dtype=None):
    """Read selected expert slots and merge; exact cast policy in module docstring."""
    if query.ndim!=2 or w1.ndim!=4 or w2.ndim!=4 or gates.ndim!=2:
        raise ValueError('expected query[B,D], w1[B,K,D,H], w2[B,K,H,D], gates[B,K]')
    batch,k,width,hidden=w1.shape
    if min(batch,k,width,hidden)<1 or query.shape!=(batch,width) or w2.shape!=(batch,k,hidden,width) or gates.shape!=(batch,k):
        raise ValueError('incompatible expert read shapes')
    if not query.is_floating_point() or any(t.dtype!=query.dtype or t.device!=query.device for t in (w1,w2,gates)):
        raise ValueError('read tensors must share real dtype/device')
    if backend not in ('eager','emulated','tilelang'): raise ValueError('unknown backend')
    if compute_dtype not in (None,torch.float16,torch.bfloat16):
        raise ValueError('compute_dtype must be None, FP16 or BF16')
    if backend=='emulated' and query.device.type!='cpu': raise ValueError('emulated is CPU only')
    if backend=='tilelang' and (query.device.type!='cuda' or query.dtype!=torch.float32 or compute_dtype not in (torch.float16,torch.bfloat16)):
        raise ValueError('TileLang expert read requires CUDA FP32 state and FP16/BF16 compute')
    q=query[:,None,:].expand(-1,k,-1).reshape(batch*k,1,width)
    a=w1.reshape(batch*k,width,hidden)
    b=w2.reshape(batch*k,hidden,width)
    compute=compute_dtype or query.dtype
    def mm(x,y):
        x,y=cast_float(x,compute,backend=backend),cast_float(y,compute,backend=backend)
        return torch.bmm(x,y) if backend=='eager' else routed_bmm(x,y,backend=backend)
    pre=cast_float(mm(q,a),query.dtype,backend=backend)
    hidden_value,_=tanh_and_slope(pre,backend=backend)
    y=cast_float(mm(hidden_value,b),query.dtype,backend=backend).reshape(batch,k,width)
    return merge_experts(y,gates,backend=backend)
