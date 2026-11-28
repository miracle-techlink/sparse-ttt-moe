"""Candidate TileLang selected-state update with explicit differentiable VJP.

The kernel does not fuse gradient construction or routing. It performs
out1=w1-lr*g1 and out2=w2-lr*g2 for contiguous FP32 tensors in one launch.
Its first and second outer VJPs use candidate TileLang kernels; a further
CUDA derivative is explicitly unsupported. CPU uses the reference.
This has not been compiled or run on CUDA/A100.
"""
from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def _build_update(n1, n2, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for the CUDA state update') from exc

    block = 256
    tiles = (max(n1, n2) + block - 1) // block

    @tilelang.jit(out_idx=[5, 6], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(w1: T.Tensor((n1,), T.float32), g1: T.Tensor((n1,), T.float32),
                 w2: T.Tensor((n2,), T.float32), g2: T.Tensor((n2,), T.float32),
                 lr: T.Tensor((1,), T.float32), out1: T.Tensor((n1,), T.float32),
                 out2: T.Tensor((n2,), T.float32)):
            with T.Kernel(tiles, threads=128) as bx:
                for i in T.Parallel(block):
                    idx = bx * block + i
                    if idx < n1:
                        out1[idx] = w1[idx] - lr[0] * g1[idx]
                    if idx < n2:
                        out2[idx] = w2[idx] - lr[0] * g2[idx]
        return main
    return make_kernel()


class _StateUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w1, g1, w2, g2, lr):
        ctx.save_for_backward(g1, g2, lr)
        with torch.cuda.device(w1.device):
            cap = torch.cuda.get_device_capability(w1.device)
            if cap < (8, 0):
                raise RuntimeError('candidate state kernel requires SM80 or newer')
            device_index = w1.device.index if w1.device.index is not None else torch.cuda.current_device()
            kernel = _build_update(w1.numel(), w2.numel(), device_index, cap)
            out1, out2 = kernel(w1.contiguous().view(-1), g1.contiguous().view(-1),
                                w2.contiguous().view(-1), g2.contiguous().view(-1),
                                lr.contiguous().reshape(1))
        return out1.reshape_as(w1), out2.reshape_as(w2)

    @staticmethod
    def backward(ctx, d1, d2):
        g1, g2, lr = ctx.saved_tensors
        # CUDA supplies two outer VJP levels; kernel precision is unverified.
        if d1 is None:
            d1 = torch.zeros_like(g1)
        if d2 is None:
            d2 = torch.zeros_like(g2)
        if g1.device.type == 'cuda':
            from .higher_order_kernel import StateVjp
            need_lr=ctx.needs_input_grad[4]
            dg1, dg2, dlr = StateVjp.apply(d1, g1, d2, g2, lr, 'tilelang', need_lr)
            return d1, dg1, d2, dg2, dlr if need_lr else None
        dlr = -((d1 * g1).sum() + (d2 * g2).sum()).reshape_as(lr)
        return d1, -lr * d1, d2, -lr * d2, dlr


def selected_state_update(w1, g1, w2, g2, lr, *, backend='tilelang'):
    """Update selected slots; emulated means CPU/PyTorch only, never fallback."""
    if not torch.is_tensor(lr):
        lr = w1.new_tensor(lr)
    if lr.numel() != 1 or lr.device != w1.device or lr.dtype != w1.dtype:
        raise ValueError('lr must be a scalar on the same device and dtype')
    if w1.shape != g1.shape or w2.shape != g2.shape:
        raise ValueError('weights and gradients must have matching shapes')
    if w1.numel() == 0 or w2.numel() == 0 or not w1.is_floating_point():
        raise ValueError('state tensors must be nonempty and real floating point')
    if any(t.device != w1.device or t.dtype != w1.dtype for t in (g1,w2,g2)):
        raise ValueError('all tensors must share device and dtype')
    if backend in ('eager', 'emulated'):
        if backend == 'emulated' and w1.device.type != 'cpu':
            raise ValueError('emulated is CPU only')
        return w1 - lr * g1, w2 - lr * g2
    if backend != 'tilelang':
        raise ValueError("backend must be 'tilelang', 'emulated' or 'eager'")
    if w1.device.type != 'cuda' or w1.dtype != torch.float32:
        raise ValueError('TileLang state update requires CUDA FP32 state')
    return _StateUpdate.apply(w1, g1, w2, g2, lr)
