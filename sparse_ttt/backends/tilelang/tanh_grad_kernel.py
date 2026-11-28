"""TileLang tanh/slope and candidate first and second TileLang VJPs.

The FP32 CUDA kernel is an unverified candidate and does not fuse head,
MoE routing or residual computation. The CPU emulation is ordinary PyTorch.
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
        raise RuntimeError('TileLang is required for the CUDA tanh kernel') from exc
    block = 256
    @tilelang.jit(out_idx=[1, 2], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(x: T.Tensor((n,), T.float32), h: T.Tensor((n,), T.float32),
                 s: T.Tensor((n,), T.float32)):
            with T.Kernel((n + block - 1) // block, threads=128) as bx:
                for i in T.Parallel(block):
                    idx = bx * block + i
                    if idx < n:
                        v = T.tanh(x[idx])
                        h[idx] = v
                        s[idx] = 1.0 - v * v
        return main
    return make_kernel()


class _TanhSlope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        with torch.cuda.device(x.device):
            cap = torch.cuda.get_device_capability(x.device)
            if cap < (8, 0):
                raise RuntimeError('candidate tanh kernel requires SM80 or newer')
            device_index = x.device.index if x.device.index is not None else torch.cuda.current_device()
            h, slope = _build(x.numel(), device_index, cap)(x.contiguous().view(-1))
        h, slope = h.reshape_as(x), slope.reshape_as(x)
        ctx.save_for_backward(h, slope)
        return h, slope

    @staticmethod
    def backward(ctx, grad_h, grad_slope):
        h, slope = ctx.saved_tensors
        if grad_h is None:
            grad_h = torch.zeros_like(h)
        if grad_slope is None:
            grad_slope = torch.zeros_like(slope)
        if h.device.type == 'cuda':
            from .higher_order_kernel import TanhVjp
            return TanhVjp.apply(h, slope, grad_h, grad_slope, 'tilelang')
        return (grad_h - 2 * h * grad_slope) * slope


def tanh_and_slope(x, *, backend='tilelang'):
    if backend in ('eager', 'emulated'):
        if backend == 'emulated' and x.device.type != 'cpu':
            raise ValueError('emulated is CPU only')
        h = torch.tanh(x)
        return h, 1 - h.square()
    if backend != 'tilelang':
        raise ValueError('unknown backend')
    if x.device.type != 'cuda' or x.dtype != torch.float32:
        raise ValueError('TileLang tanh kernel requires CUDA FP32 input')
    if x.numel() < 1:
        raise ValueError('tanh input must be nonempty')
    return _TanhSlope.apply(x)
