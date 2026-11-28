"""Unverified FP32 TileLang product for the inner tanh gradient."""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _build(n, device_index, capability):
    del device_index, capability
    import tilelang
    import tilelang.language as T
    block = 256
    @tilelang.jit(out_idx=[2], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(a: T.Tensor((n,), T.float32), b: T.Tensor((n,), T.float32),
                 out: T.Tensor((n,), T.float32)):
            with T.Kernel((n + block - 1) // block, threads=128) as bx:
                for i in T.Parallel(block):
                    idx = bx * block + i
                    if idx < n:
                        out[idx] = a[idx] * b[idx]
        return main
    return make_kernel()


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        with torch.cuda.device(a.device):
            cap = torch.cuda.get_device_capability(a.device)
            if cap < (8, 0):
                raise RuntimeError('candidate product kernel requires SM80 or newer')
            index = a.device.index if a.device.index is not None else torch.cuda.current_device()
            out = _build(a.numel(), index, cap)(a.contiguous().view(-1), b.contiguous().view(-1))
        return out.reshape_as(a)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        if a.device.type == 'cuda':
            if torch.is_grad_enabled():
                # Re-enter the same differentiable TileLang product so the
                # next VJP also remains on the requested backend.
                return _Product.apply(grad, b), _Product.apply(grad, a)
            from .vjp_kernels import product_vjp
            return product_vjp(a, b, grad)
        return grad * b, grad * a


def gradient_product(a, b, *, backend='tilelang'):
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError('pointwise inputs must share shape, dtype and device')
    if a.numel() == 0 or not a.is_floating_point():
        raise ValueError('pointwise inputs must be nonempty and real floating point')
    if backend in ('eager', 'emulated'):
        if backend == 'emulated' and a.device.type != 'cpu':
            raise ValueError('emulated is CPU only')
        return a * b
    if backend != 'tilelang':
        raise ValueError('unknown backend')
    if a.device.type != 'cuda' or a.dtype != torch.float32 or a.numel() == 0:
        raise ValueError('candidate gradient product requires nonempty CUDA FP32 tensors')
    return _Product.apply(a, b)
