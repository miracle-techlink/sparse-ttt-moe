"""Session masking and detached feedback packing: TileLang candidates.

The CUDA kernels below are source candidates only: they have NOT been compiled
or run on A100. Each batch row is independent. Invalid rows may contain NaNs:
the kernels branch before loading values instead of multiplying them by zero.
No CPU fallback is allowed when backend='tilelang'. CPU emulation runs the
same custom autograd wrapper with PyTorch for mathematical tests only.
"""
from functools import lru_cache
import math
import torch


def _check_backend(x, valid, backend):
    if not isinstance(x,torch.Tensor) or x.ndim < 2 or not x.is_floating_point():
        raise ValueError('x must be real floating tensor [B,...] with nonempty tail')
    if min(*x.shape) < 1:
        raise ValueError('batch and tail dimensions must be positive')
    if not isinstance(valid,torch.Tensor) or valid.shape != (x.shape[0],) or valid.dtype != torch.bool or valid.device != x.device:
        raise ValueError('valid must be bool[B] on the input device')
    if backend not in ('eager','emulated','tilelang'):
        raise ValueError('unknown packing backend')
    if backend == 'emulated' and x.device.type != 'cpu':
        raise ValueError('emulated is CPU-only, not a GPU fallback')
    if backend == 'tilelang' and (x.device.type != 'cuda' or x.dtype != torch.float32 or torch.version.cuda is None):
        raise ValueError('TileLang masking/packing requires CUDA FP32 input and bool valid')


@lru_cache(maxsize=128)
def _build_mask(batch, size, device_index, capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA session masking') from exc
    block=128

    @tilelang.jit(out_idx=[2],target='cuda')
    def build():
        @T.prim_func
        def main(x:T.Tensor((batch,size),T.float32), valid:T.Tensor((batch,),T.bool),
                 out:T.Tensor((batch,size),T.float32)):
            with T.Kernel(batch,(size+block-1)//block,threads=128) as (row,tile):
                for i in T.Parallel(block):
                    col=tile*block+i
                    if col<size:
                        if valid[row]:
                            out[row,col]=x[row,col]
                        else:
                            out[row,col]=0.0
        return main
    return build()


@lru_cache(maxsize=128)
def _build_pack(batch, sensors, device_index, capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA feedback packing') from exc
    block=128

    @tilelang.jit(out_idx=[2],target='cuda')
    def build():
        @T.prim_func
        def main(target:T.Tensor((batch,sensors),T.float32), valid:T.Tensor((batch,),T.bool),
                 out:T.Tensor((batch,sensors+1),T.float32)):
            with T.Kernel(batch,(sensors+1+block-1)//block,threads=128) as (row,tile):
                for i in T.Parallel(block):
                    col=tile*block+i
                    if col<sensors:
                        if valid[row]:
                            out[row,col]=target[row,col]
                        else:
                            out[row,col]=0.0
                    elif col==sensors:
                        if valid[row]:
                            out[row,col]=1.0
                        else:
                            out[row,col]=0.0
        return main
    return build()


def _cuda_context(x):
    cap=torch.cuda.get_device_capability(x.device)
    if cap < (8,0):
        raise RuntimeError('candidate session packing requires SM80 or newer')
    device_index=x.device.index if x.device.index is not None else torch.cuda.current_device()
    return device_index,cap


def _mask_raw(x,valid,backend):
    b=x.shape[0]
    if backend != 'tilelang':
        return torch.where(valid.reshape(b,*([1]*(x.ndim-1))),x,torch.zeros_like(x))
    n=math.prod(x.shape[1:])
    with torch.cuda.device(x.device):
        device_index,capability=_cuda_context(x)
        out=_build_mask(b,n,device_index,capability)(x.contiguous().reshape(b,n),valid.contiguous())
    return out.reshape_as(x)


class _SessionMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,valid,backend):
        ctx.save_for_backward(valid)
        ctx.backend=backend
        return _mask_raw(x,valid,backend)

    @staticmethod
    def backward(ctx,grad):
        valid,=ctx.saved_tensors
        # Same masking operator is its own VJP; recursively applying it keeps
        # higher-order paths explicit and avoids an implicit PyTorch CUDA path.
        return _SessionMask.apply(grad,valid,ctx.backend),None,None


def mask_session(x,valid,*,backend='tilelang'):
    """Mask invalid rows of real x[B,...]; output/gradient are zero there.

    The valid mask is boolean, not differentiable. Noncontiguous input and
    grad are accepted but CUDA materializes contiguous copies, included in
    runtime. Valid x values (including NaN) are preserved, not checked.
    """
    _check_backend(x,valid,backend)
    if backend == 'eager':
        return _mask_raw(x,valid,backend)
    return _SessionMask.apply(x,valid,backend)



@lru_cache(maxsize=128)
def _build_physical_mask(batch, nq, n1, n2, ng, device_index, capability):
    """Mask all four independent session tensors with one CUDA launch."""
    del device_index, capability
    import tilelang
    import tilelang.language as T
    block=128
    tiles=(max(nq,n1,n2,ng)+block-1)//block

    @tilelang.jit(out_idx=[5,6,7,8],target='cuda')
    def build():
        @T.prim_func
        def main(q:T.Tensor((batch,nq),T.float32),
                 w1:T.Tensor((batch,n1),T.float32),
                 w2:T.Tensor((batch,n2),T.float32),
                 gate:T.Tensor((batch,ng),T.float32),
                 valid:T.Tensor((batch,),T.bool),
                 oq:T.Tensor((batch,nq),T.float32),
                 o1:T.Tensor((batch,n1),T.float32),
                 o2:T.Tensor((batch,n2),T.float32),
                 og:T.Tensor((batch,ng),T.float32)):
            with T.Kernel(batch,tiles,threads=128) as (row,tile):
                for i in T.Parallel(block):
                    col=tile*block+i
                    if valid[row]:
                        if col<nq: oq[row,col]=q[row,col]
                        if col<n1: o1[row,col]=w1[row,col]
                        if col<n2: o2[row,col]=w2[row,col]
                        if col<ng: og[row,col]=gate[row,col]
                    else:
                        if col<nq: oq[row,col]=0.0
                        if col<n1: o1[row,col]=0.0
                        if col<n2: o2[row,col]=0.0
                        if col<ng: og[row,col]=0.0
        return main
    return build()


def _physical_mask_raw(q,w1,w2,gates,valid,backend):
    tensors=(q,w1,w2,gates)
    if backend!='tilelang':
        return tuple(_mask_raw(t,valid,backend) for t in tensors)
    batch=q.shape[0]
    sizes=tuple(math.prod(t.shape[1:]) for t in tensors)
    with torch.cuda.device(q.device):
        device_index,capability=_cuda_context(q)
        kernel=_build_physical_mask(batch,*sizes,device_index,capability)
        outputs=kernel(*(t.contiguous().reshape(batch,n) for t,n in zip(tensors,sizes)),
                       valid.contiguous())
    return tuple(out.reshape_as(t) for out,t in zip(outputs,tensors))


class _PhysicalMask(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,w1,w2,gates,valid,backend):
        ctx.save_for_backward(valid)
        ctx.backend=backend
        outputs=_physical_mask_raw(q,w1,w2,gates,valid,backend)
        # Unlike independent calls, a multi-output Function marks all outputs
        # differentiable if any input needs grad. Preserve the original
        # per-input contract and avoid unnecessary backward edges.
        nondiff=tuple(out for i,out in enumerate(outputs) if not ctx.needs_input_grad[i])
        if nondiff:
            ctx.mark_non_differentiable(*nondiff)
        return outputs

    @staticmethod
    def backward(ctx,dq,dw1,dw2,dgates):
        valid,=ctx.saved_tensors
        # The independent masks are self-adjoint. Re-entering this custom
        # Function preserves a differentiable graph for higher-order VJPs.
        grads=_PhysicalMask.apply(dq,dw1,dw2,dgates,valid,ctx.backend)
        return (*grads,None,None)

def mask_physical_inputs(q,w1,w2,gates,valid,*,backend='tilelang'):
    """Mask [B,D], [B,K,D,H], [B,K,H,D], [B,K] independently.

    Selected states are not modified in-place. No scatter or session-identity
    validation is performed by this function.
    """
    if q.ndim != 2 or w1.ndim != 4 or w2.ndim != 4 or gates.ndim != 2:
        raise ValueError('expected q[B,D], w1[B,K,D,H], w2[B,K,H,D], gates[B,K]')
    b,k,d,h=w1.shape
    if q.shape != (b,d) or w2.shape != (b,k,h,d) or gates.shape != (b,k):
        raise ValueError('incompatible physical input dimensions')
    if any(t.dtype != q.dtype or t.device != q.device for t in (w1,w2,gates)):
        raise ValueError('physical inputs must share dtype and device')
    for t in (q,w1,w2,gates):
        _check_backend(t,valid,backend)
    if backend == 'eager':
        return _physical_mask_raw(q,w1,w2,gates,valid,backend)
    return _PhysicalMask.apply(q,w1,w2,gates,valid,backend)


def pack_target_valid(target,valid,*,backend='tilelang'):
    """Return [target[B,P], valid[B,1]] as detached [B,P+1].

    Invalid target rows are zero even if target has NaNs. Physical supervision
    is deliberately stop-gradient in all backends. No GPU synchronization or
    validity check of active target values is performed here.
    """
    if not isinstance(target,torch.Tensor) or target.ndim != 2:
        raise ValueError('target must be [B,P]')
    _check_backend(target,valid,backend)
    target=target.detach()
    if backend != 'tilelang':
        safe=torch.where(valid[:,None],target,torch.zeros_like(target))
        return torch.cat((safe,valid[:,None].to(dtype=target.dtype)),dim=1)
    with torch.cuda.device(target.device):
        device_index,capability=_cuda_context(target)
        return _build_pack(target.shape[0],target.shape[1],device_index,capability)(
            target.contiguous(),valid.contiguous())


@lru_cache(maxsize=128)
def _build_and(batch,device_index,capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA validity combination') from exc
    block=128

    @tilelang.jit(out_idx=[2],target='cuda')
    def build():
        @T.prim_func
        def main(active:T.Tensor((batch,),T.bool),feedback:T.Tensor((batch,),T.bool),
                 out:T.Tensor((batch,),T.bool)):
            with T.Kernel((batch+block-1)//block,threads=128) as tile:
                for i in T.Parallel(block):
                    j=tile*block+i
                    if j<batch:
                        if active[j]:
                            out[j]=feedback[j]
                        else:
                            out[j]=False
        return main
    return build()


def combine_valid(active,feedback,*,backend='tilelang'):
    """Return bool[B] conjunction without reading device contents on host.

    Both input masks must be bool[B] on the same device; no gradients apply.
    CUDA accepts noncontiguous masks via explicit contiguous copies. Execution
    is unverified on A100; correctness must be established on the target GPU.
    """
    if (not isinstance(active,torch.Tensor) or not isinstance(feedback,torch.Tensor) or
            active.ndim!=1 or active.numel()<1 or feedback.shape!=active.shape or
            active.dtype!=torch.bool or feedback.dtype!=torch.bool or active.device!=feedback.device):
        raise ValueError('active and feedback must be same-device nonempty bool[B]')
    if backend not in ('eager','emulated','tilelang'):
        raise ValueError('unknown validity backend')
    if backend=='emulated' and active.device.type!='cpu':
        raise ValueError('emulated is CPU-only, not a GPU fallback')
    if backend=='tilelang' and (active.device.type!='cuda' or torch.version.cuda is None):
        raise ValueError('TileLang validity combination requires CUDA')
    if backend!='tilelang':
        return active & feedback
    with torch.cuda.device(active.device):
        device_index,capability=_cuda_context(active)
        return _build_and(active.numel(),device_index,capability)(
            active.contiguous(),feedback.contiguous())


@lru_cache(maxsize=128)
def _build_integer_cast(size, source_name, device_index, capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for integer metadata conversion') from exc
    block=256
    if source_name=='int64':
        @tilelang.jit(out_idx=[1],target='cuda')
        def build():
            @T.prim_func
            def main(x:T.Tensor((size,),T.int64),out:T.Tensor((size,),T.int32)):
                with T.Kernel((size+block-1)//block,threads=128) as tile:
                    for i in T.Parallel(block):
                        j=tile*block+i
                        if j<size:
                            out[j]=T.cast(x[j],T.int32)
            return main
        return build()
    if source_name=='bool':
        @tilelang.jit(out_idx=[1],target='cuda')
        def build():
            @T.prim_func
            def main(x:T.Tensor((size,),T.bool),out:T.Tensor((size,),T.int32)):
                with T.Kernel((size+block-1)//block,threads=128) as tile:
                    for i in T.Parallel(block):
                        j=tile*block+i
                        if j<size:
                            if x[j]:
                                out[j]=1
                            else:
                                out[j]=0
            return main
        return build()
    raise ValueError('unknown source metadata dtype')


def cast_indices_int32(indices,*,validated=False,backend='tilelang'):
    """Convert integer indices to int32, AFTER caller checks valid range.

    Caller must first verify all expert IDs are in [0,E), E < 2**31, and any
    uniqueness requirements of the downstream op. Passing validated=True is
    an explicit caller contract, not a range check by this function. Without
    that precondition, narrowing int64 can overflow and cause invalid access.
    """
    if not isinstance(indices,torch.Tensor) or indices.ndim!=2 or indices.numel()<1:
        raise ValueError('indices must be nonempty [B,K]')
    if indices.dtype not in (torch.int32,torch.int64):
        raise ValueError('indices must be int32 or int64')
    if validated is not True:
        raise ValueError('indices must be range-validated before narrowing')
    if backend not in ('eager','emulated','tilelang'):
        raise ValueError('unknown integer conversion backend')
    if backend=='emulated' and indices.device.type!='cpu':
        raise ValueError('emulated is CPU-only, not a GPU fallback')
    if backend=='tilelang' and (indices.device.type!='cuda' or torch.version.cuda is None):
        raise ValueError('TileLang integer conversion requires CUDA')
    if indices.dtype==torch.int32:
        return indices
    if backend!='tilelang':
        return indices.to(torch.int32)
    with torch.cuda.device(indices.device):
        device_index,capability=_cuda_context(indices)
        out=_build_integer_cast(indices.numel(),'int64',device_index,capability)(indices.contiguous().reshape(-1))
    return out.reshape_as(indices)


def cast_mask_int32(mask,*,backend='tilelang'):
    """Convert nonempty bool[B] metadata to int32[B], no host synchronization."""
    if not isinstance(mask,torch.Tensor) or mask.ndim!=1 or mask.numel()<1 or mask.dtype!=torch.bool:
        raise ValueError('mask must be nonempty bool[B]')
    if backend not in ('eager','emulated','tilelang'):
        raise ValueError('unknown mask conversion backend')
    if backend=='emulated' and mask.device.type!='cpu':
        raise ValueError('emulated is CPU-only, not a GPU fallback')
    if backend=='tilelang' and (mask.device.type!='cuda' or torch.version.cuda is None):
        raise ValueError('TileLang mask conversion requires CUDA')
    if backend!='tilelang':
        return mask.to(torch.int32)
    with torch.cuda.device(mask.device):
        device_index,capability=_cuda_context(mask)
        return _build_integer_cast(mask.numel(),'bool',device_index,capability)(mask.contiguous())


@lru_cache(maxsize=128)
def _build_cast(size, source_name, dest_name, device_index, capability):
    del device_index,capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA dtype conversion') from exc
    source={'float32':T.float32, 'float16':T.float16, 'bfloat16':T.bfloat16}[source_name]
    dest={'float32':T.float32, 'float16':T.float16, 'bfloat16':T.bfloat16}[dest_name]
    block=256

    @tilelang.jit(out_idx=[1],target='cuda')
    def build():
        @T.prim_func
        def main(x:T.Tensor((size,),source),out:T.Tensor((size,),dest)):
            with T.Kernel((size+block-1)//block,threads=128) as tile:
                for i in T.Parallel(block):
                    j=tile*block+i
                    if j<size:
                        out[j]=T.cast(x[j],dest)
        return main
    return build()


def _cast_raw(x,dtype,backend):
    if backend != 'tilelang':
        return x.to(dtype)
    with torch.cuda.device(x.device):
        device_index,capability=_cuda_context(x)
        names={torch.float32:'float32',torch.float16:'float16',torch.bfloat16:'bfloat16'}
        out=_build_cast(x.numel(),names[x.dtype],names[dtype],device_index,capability)(x.contiguous().reshape(-1))
    return out.reshape_as(x)


class _FloatCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dtype,backend):
        ctx.input_dtype=x.dtype
        ctx.backend=backend
        return _cast_raw(x,dtype,backend)

    @staticmethod
    def backward(ctx,grad):
        # PyTorch's floating cast VJP converts the incoming gradient to the
        # original dtype. The recursive call preserves higher-order graphs.
        return _FloatCast.apply(grad,ctx.input_dtype,ctx.backend),None,None


def cast_float(x,dtype,*,backend='tilelang'):
    """Floating dtype conversion and VJP, with explicit backend selection.

    CUDA candidate supports FP32 / FP16 / BF16 only. Its rounding and special
    values must be checked against the installed TileLang/CUDA versions on the
    target GPU. No implicit fallback; noncontiguous inputs are materialized.
    CPU emulation follows PyTorch cast semantics and is not a CUDA test.
    """
    if not isinstance(x,torch.Tensor) or not x.is_floating_point() or x.numel() < 1:
        raise ValueError('x must be a nonempty real floating tensor')
    if dtype not in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
        raise ValueError('target dtype must be real floating point')
    if backend not in ('eager','emulated','tilelang'):
        raise ValueError('unknown cast backend')
    if backend=='emulated' and x.device.type!='cpu':
        raise ValueError('emulated is CPU-only, not a GPU fallback')
    if backend=='tilelang' and (x.device.type!='cuda' or torch.version.cuda is None or
                                x.dtype not in (torch.float32,torch.float16,torch.bfloat16) or
                                dtype not in (torch.float32,torch.float16,torch.bfloat16)):
        raise ValueError('TileLang cast requires CUDA FP32, FP16 or BF16 input/output')
    if x.dtype==dtype:
        return x
    if backend=='eager':
        return x.to(dtype)
    return _FloatCast.apply(x,dtype,backend)
