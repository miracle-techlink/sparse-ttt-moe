"""Functional session-local expert gather/scatter with explicit VJPs.

CUDA TileLang paths are research candidates tested on A100 for selected shapes. Packing copies and
index validation can synchronize the device and must be included in profiling.
Each batch row is a distinct session. Indices within a row must be unique,
including inactive rows. This contract avoids ambiguous scatter derivatives.
"""
from functools import lru_cache
import math
import torch


@lru_cache(maxsize=128)
def _kernel(kind, batch, experts, topk, size, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang required for state I/O') from exc
    block = 128
    if kind == 'gather':
        @tilelang.jit(out_idx=[2], target='cuda')
        def build():
            @T.prim_func
            def main(state: T.Tensor((batch, experts, size), T.float32),
                     idx: T.Tensor((batch, topk), T.int32),
                     output: T.Tensor((batch, topk, size), T.float32)):
                with T.Kernel(batch, topk, (size + block - 1) // block, threads=128) as (b, k, tile):
                    for j in T.Parallel(block):
                        d = tile * block + j
                        if d < size:
                            output[b, k, d] = state[b, idx[b, k], d]
            return main
        return build()
    if kind == 'scatter':
        @tilelang.jit(out_idx=[4], target='cuda')
        def build():
            @T.prim_func
            def main(state: T.Tensor((batch, experts, size), T.float32),
                     idx: T.Tensor((batch, topk), T.int32),
                     values: T.Tensor((batch, topk, size), T.float32),
                     active: T.Tensor((batch,), T.int32),
                     output: T.Tensor((batch, experts, size), T.float32)):
                with T.Kernel(batch, experts, (size + block - 1) // block, threads=128) as (b, e, tile):
                    for j in T.Parallel(block):
                        d = tile * block + j
                        if d < size:
                            output[b, e, d] = state[b, e, d]
                            for k in T.serial(topk):
                                if active[b] != 0 and idx[b, k] == e:
                                    output[b, e, d] = values[b, k, d]
            return main
        return build()
    if kind == 'mask':
        @tilelang.jit(out_idx=[2], target='cuda')
        def build():
            @T.prim_func
            def main(values: T.Tensor((batch, topk, size), T.float32),
                     active: T.Tensor((batch,), T.int32),
                     output: T.Tensor((batch, topk, size), T.float32)):
                with T.Kernel(batch, topk, (size + block - 1) // block, threads=128) as (b, k, tile):
                    for j in T.Parallel(block):
                        d = tile * block + j
                        if d < size:
                            if active[b] != 0:
                                output[b, k, d] = values[b, k, d]
                            else:
                                output[b, k, d] = 0.0
            return main
        return build()
    raise ValueError('unknown state I/O kernel')


def _dimensions(state, indices, backend, *, check_indices=True):
    if not isinstance(state, torch.Tensor) or state.ndim < 3 or not state.is_floating_point():
        raise ValueError('state must be real floating [B,E,...] with nonempty tail')
    if not isinstance(indices, torch.Tensor) or indices.ndim != 2 or indices.shape[0] != state.shape[0]:
        raise ValueError('indices must be [B,K]')
    b, e = state.shape[:2]
    k = indices.shape[1]
    if min(b, e, k, *state.shape[2:]) < 1 or k > e:
        raise ValueError('nonempty B/E/K/tail and K <= E required')
    if indices.dtype not in (torch.int32, torch.int64) or indices.device != state.device:
        raise ValueError('indices must be int32/int64 on state device')
    if e >= 2**31:
        raise ValueError('expert dimension must fit int32')
    if backend not in ('eager', 'emulated', 'tilelang'):
        raise ValueError('unknown state I/O backend')
    if backend == 'emulated' and state.device.type != 'cpu':
        raise ValueError('emulated is CPU-only, not a GPU fallback')
    if backend == 'tilelang' and (state.device.type != 'cuda' or state.dtype != torch.float32 or torch.version.cuda is None):
        raise ValueError('TileLang state I/O requires CUDA FP32; no fallback')
    if backend == 'tilelang' and (max(e, k) > 65535 or (math.prod(state.shape[2:]) + 127) // 128 > 65535):
        raise ValueError('state I/O candidate exceeds CUDA y/z grid dimensions')
    # One strict status read instead of independent range and sort reads.
    # Keep int64 until after validation: truncation before checking can hide
    # out-of-range values. CUDA callers provide a private snapshot below.
    if check_indices:
        from .validation_kernel import validate_indices
        validate_indices(indices, e, backend=backend)
    return b, e, k, math.prod(state.shape[2:])


def _gather_raw(state, indices, backend):
    b,e = state.shape[:2]; k=indices.shape[1]; n=math.prod(state.shape[2:])
    if backend != 'tilelang':
        index = indices.long().reshape(b,k,*([1]*(state.ndim-2))).expand(b,k,*state.shape[2:])
        return torch.gather(state,1,index)
    with torch.cuda.device(state.device):
        from .packing_kernel import cast_indices_int32
        cap=torch.cuda.get_device_capability(state.device)
        if cap < (8,0): raise RuntimeError('state I/O candidate requires SM80+')
        dev=state.device.index if state.device.index is not None else torch.cuda.current_device()
        out=_kernel('gather',b,e,k,n,dev,cap)(state.contiguous().reshape(b,e,n), cast_indices_int32(indices,validated=True,backend='tilelang').contiguous())
    return out.reshape(b,k,*state.shape[2:])


def _scatter_raw(state, indices, values, active, backend):
    b,e=state.shape[:2]; k=indices.shape[1]; n=math.prod(state.shape[2:])
    if backend != 'tilelang':
        index=indices.long().reshape(b,k,*([1]*(state.ndim-2))).expand_as(values)
        original=torch.gather(state,1,index)
        v=torch.where(active.reshape(b,*([1]*(state.ndim-1))),values,original)
        return state.scatter(1,index,v)
    with torch.cuda.device(state.device):
        from .packing_kernel import cast_indices_int32, cast_mask_int32
        cap=torch.cuda.get_device_capability(state.device)
        if cap < (8,0): raise RuntimeError('state I/O candidate requires SM80+')
        dev=state.device.index if state.device.index is not None else torch.cuda.current_device()
        out=_kernel('scatter',b,e,k,n,dev,cap)(state.contiguous().reshape(b,e,n),cast_indices_int32(indices,validated=True,backend='tilelang').contiguous(),values.contiguous().reshape(b,k,n),cast_mask_int32(active,backend='tilelang').contiguous())
    return out.reshape_as(state)


def _mask_raw(values, active, backend):
    b,k=values.shape[:2]; n=math.prod(values.shape[2:])
    if backend != 'tilelang':
        return torch.where(active.reshape(b,*([1]*(values.ndim-1))),values,torch.zeros_like(values))
    with torch.cuda.device(values.device):
        from .packing_kernel import cast_mask_int32
        cap=torch.cuda.get_device_capability(values.device)
        if cap < (8,0): raise RuntimeError('state I/O candidate requires SM80+')
        dev=values.device.index if values.device.index is not None else torch.cuda.current_device()
        out=_kernel('mask',b,1,k,n,dev,cap)(values.contiguous().reshape(b,k,n),cast_mask_int32(active,backend='tilelang').contiguous())
    return out.reshape_as(values)


class _Mask(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, active, backend):
        ctx.save_for_backward(active); ctx.backend=backend
        return _mask_raw(values,active,backend)
    @staticmethod
    def backward(ctx, grad):
        active,=ctx.saved_tensors
        return _Mask.apply(grad,active,ctx.backend),None,None


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, indices, backend):
        ctx.save_for_backward(indices); ctx.shape=state.shape; ctx.backend=backend
        return _gather_raw(state,indices,backend)
    @staticmethod
    def backward(ctx, grad):
        indices,=ctx.saved_tensors
        empty=grad.new_zeros(ctx.shape)
        active=torch.ones(ctx.shape[0],device=grad.device,dtype=torch.bool)
        return _Scatter.apply(empty,indices,grad,active,ctx.backend),None,None


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, indices, values, active, backend):
        ctx.save_for_backward(indices,active); ctx.backend=backend
        return _scatter_raw(state,indices,values,active,backend)
    @staticmethod
    def backward(ctx, grad):
        indices,active=ctx.saved_tensors
        gathered=_Gather.apply(grad,indices,ctx.backend)
        # Replacing selected slots with zeros yields gradient for old state.
        old=_Scatter.apply(grad,indices,torch.zeros_like(gathered),active,ctx.backend)
        selected=_Mask.apply(gathered,active,ctx.backend)
        return old,None,selected,None,None


def selected_gather(state, indices, *, backend='tilelang'):
    """Gather one distinct expert per index per session, retaining autograd."""
    if backend == 'tilelang' and isinstance(indices, torch.Tensor):
        # The checked tensor must be the one consumed later, even if a caller
        # mutates its original tensor while kernels are queued.
        indices = indices.contiguous().clone()
    _dimensions(state,indices,backend)
    return _Gather.apply(state,indices,backend)


def selected_scatter(state, indices, values, active=None, *, backend='tilelang'):
    """Functional replacement; inactive sessions retain every original value."""
    if backend == 'tilelang' and isinstance(indices, torch.Tensor):
        indices = indices.contiguous().clone()
    b,e,k,_=_dimensions(state,indices,backend)
    if values.shape != (b,k,*state.shape[2:]) or values.device != state.device or values.dtype != state.dtype:
        raise ValueError('values must match selected state shape/dtype/device')
    if active is None: active=torch.ones(b,device=state.device,dtype=torch.bool)
    if active.shape != (b,) or active.dtype != torch.bool or active.device != state.device:
        raise ValueError('active must be bool[B] on state device')
    return _Scatter.apply(state,indices,values,active,backend)


def _checked_pair(state1, state2, indices, backend):
    """Snapshot and validate shared indices once for two same-layout states."""
    if backend == 'tilelang' and isinstance(indices, torch.Tensor):
        indices = indices.contiguous().clone()
    b,e,k,_ = _dimensions(state1,indices,backend)
    b2,e2,k2,_ = _dimensions(state2,indices,backend,check_indices=False)
    if (b,e,k) != (b2,e2,k2):
        raise ValueError('paired states must have the same sessions and experts')
    return indices,b,k


def selected_gather_pair(state1, state2, indices, *, backend='tilelang'):
    """Gather two expert states using one shared, strictly validated snapshot."""
    indices,_,_ = _checked_pair(state1,state2,indices,backend)
    return (_Gather.apply(state1,indices,backend),
            _Gather.apply(state2,indices,backend))


def selected_scatter_pair(state1, state2, indices, values1, values2, active=None, *, backend='tilelang'):
    """Replace two expert states, validating their common indices only once."""
    indices,b,k = _checked_pair(state1,state2,indices,backend)
    for state,values in ((state1,values1),(state2,values2)):
        if values.shape != (b,k,*state.shape[2:]) or values.device != state.device or values.dtype != state.dtype:
            raise ValueError('values must match selected state shape/dtype/device')
    if active is None:
        active = torch.ones(b,device=state1.device,dtype=torch.bool)
    if active.shape != (b,) or active.dtype != torch.bool or active.device != state1.device or state2.device != state1.device:
        raise ValueError('active must be bool[B] on the state device')
    return (_Scatter.apply(state1,indices,values1,active,backend),
            _Scatter.apply(state2,indices,values2,active,backend))
