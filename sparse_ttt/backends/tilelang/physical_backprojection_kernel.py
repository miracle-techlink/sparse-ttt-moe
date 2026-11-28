"""Candidate FP32 physical residual/head backprojection + gate broadcast.

One output per (session, selected expert, width). Forward and first and
second VJPs are candidate TileLang kernels. Further CUDA VJP is unsupported.
The CUDA kernel has not been compiled or numerically verified on an A100.
"""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _build(batch, topk, width, sensors, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for physical backprojection') from exc

    block = 128
    @tilelang.jit(out_idx=[4], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(pred: T.Tensor((batch, sensors), T.float32),
                 head: T.Tensor((sensors, width), T.float32),
                 gates: T.Tensor((batch, topk), T.float32),
                 target_valid: T.Tensor((batch, sensors + 1), T.float32),
                 out: T.Tensor((batch, topk, width), T.float32)):
            with T.Kernel(batch, (width + block - 1) // block, threads=128) as (b, tile):
                accum = T.alloc_fragment((block,), T.float32)
                T.clear(accum)
                for p in T.serial(sensors):
                    for i in T.Parallel(block):
                        d = tile * block + i
                        if d < width and target_valid[b, sensors] > 0.5:
                            accum[i] += (pred[b, p] - target_valid[b, p]) * head[p, d] / sensors
                for e in T.serial(topk):
                    for i in T.Parallel(block):
                        d = tile * block + i
                        if d < width:
                            out[b, e, d] = gates[b, e] * accum[i]
        return main
    return make_kernel()


class _Backprojection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prediction, head, gates, target, valid):
        ctx.save_for_backward(prediction, head, gates, target, valid)
        batch, sensors = prediction.shape
        topk, width = gates.shape[1], head.shape[1]
        from .packing_kernel import pack_target_valid, mask_session
        packed = pack_target_valid(target,valid,backend='tilelang')
        safe_gates = mask_session(gates,valid,backend='tilelang')
        with torch.cuda.device(prediction.device):
            cap = torch.cuda.get_device_capability(prediction.device)
            if cap < (8, 0):
                raise RuntimeError('candidate physical backprojection requires SM80 or newer')
            index = prediction.device.index if prediction.device.index is not None else torch.cuda.current_device()
            kernel = _build(batch, topk, width, sensors, index, cap)
            return kernel(prediction.contiguous(), head.contiguous(), safe_gates.contiguous(), packed)

    @staticmethod
    def backward(ctx, d_out):
        prediction, head, gates, target, valid = ctx.saved_tensors
        if prediction.device.type == 'cuda':
            from .backprojection_second import BackprojectionVjp
            d_pred,d_head,d_gate = BackprojectionVjp.apply(prediction,head,gates,target,valid,d_out,'tilelang')
            return d_pred,d_head,d_gate,None,None
        mask = valid[:, None]
        safe_target = torch.where(mask, target, torch.zeros_like(target))
        residual = torch.where(mask, prediction - safe_target, torch.zeros_like(prediction))
        sensors = prediction.shape[1]
        u = (residual / sensors) @ head
        safe_out = torch.where(mask[..., None], d_out, torch.zeros_like(d_out))
        d_gate = (safe_out * u[:, None, :]).sum(dim=-1)
        safe_gates = torch.where(mask, gates, torch.zeros_like(gates))
        d_u = (safe_out * safe_gates[..., None]).sum(dim=1)
        d_pred = torch.where(mask, (d_u @ head.transpose(0, 1)) / sensors, torch.zeros_like(prediction))
        d_head = (residual / sensors).transpose(0, 1) @ d_u
        return d_pred, d_head, d_gate, None, None


def physical_backprojection(prediction, head, gates, target, valid, *, backend='tilelang'):
    """Compute gate[b,e] * (head.T @ residual/P), target detached.

    prediction,target [B,P], head [P,D], gates [B,K], valid bool [B]. Invalid
    target may contain NaN; output and gradients caused by it are exactly zero.
    """
    if prediction.ndim != 2 or head.ndim != 2 or gates.ndim != 2:
        raise ValueError('prediction[B,P], head[P,D] and gates[B,K] required')
    batch, sensors = prediction.shape
    if (min(batch, sensors, head.shape[1], gates.shape[1]) <= 0 or
            head.shape[0] != sensors or gates.shape[0] != batch or
            target.shape != prediction.shape):
        raise ValueError('incompatible physical backprojection dimensions')
    if valid.shape != (batch,) or valid.dtype != torch.bool or valid.device != prediction.device:
        raise ValueError('valid must be boolean [B] on prediction device')
    if not prediction.is_floating_point() or any(x.dtype != prediction.dtype or x.device != prediction.device for x in (head, gates, target)):
        raise ValueError('inputs must share a real floating dtype and device')
    if backend in ('eager', 'emulated'):
        if backend == 'emulated' and prediction.device.type != 'cpu':
            raise ValueError('emulated is CPU only')
        safe_target = torch.where(valid[:, None], target.detach(), torch.zeros_like(target))
        residual = torch.where(valid[:, None], prediction - safe_target, torch.zeros_like(prediction))
        safe_gates = torch.where(valid[:, None], gates, torch.zeros_like(gates))
        return safe_gates[..., None] * ((residual / sensors) @ head)[:, None, :]
    if backend != 'tilelang':
        raise ValueError('unknown backend')
    if prediction.device.type != 'cuda' or prediction.dtype != torch.float32:
        raise ValueError('candidate physical backprojection requires CUDA FP32 inputs')
    return _Backprojection.apply(prediction, head, gates, target.detach(), valid)
