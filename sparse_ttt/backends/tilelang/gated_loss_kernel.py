"""Correctness-first serial TileLang joint-expert physical prediction/loss.

This deliberately simple FP32 candidate computes one session per CTA; it is
not a performance-optimized reduction. Both its ordinary outer VJP and a
further VJP use serial TileLang candidates. No A100 validation was performed.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F


@lru_cache(maxsize=128)
def _build(batch, topk, width, sensors, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for gated physical loss') from exc

    @tilelang.jit(out_idx=[5, 6], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(expert: T.Tensor((batch, topk, width), T.float32),
                 gates: T.Tensor((batch, topk), T.float32),
                 head: T.Tensor((sensors, width), T.float32),
                 bias: T.Tensor((sensors,), T.float32),
                 target_valid: T.Tensor((batch, sensors + 1), T.float32),
                 pred: T.Tensor((batch, sensors), T.float32),
                 loss: T.Tensor((batch,), T.float32)):
            with T.Kernel(batch, threads=32) as b:
                acc = T.alloc_local((1,), T.float32)
                merged = T.alloc_local((1,), T.float32)
                total = T.alloc_local((1,), T.float32)
                for _ in T.Parallel(1):
                    total[0] = 0.0
                    for p in T.serial(sensors):
                        acc[0] = bias[p]
                        for d in T.serial(width):
                            merged[0] = 0.0
                            for e in T.serial(topk):
                                merged[0] += gates[b, e] * expert[b, e, d]
                            acc[0] += head[p, d] * merged[0]
                        pred[b, p] = acc[0]
                        if target_valid[b, sensors] > 0.5:
                            total[0] += (acc[0] - target_valid[b, p]) * (acc[0] - target_valid[b, p])
                    loss[b] = total[0] / (2.0 * sensors)
        return main
    return make_kernel()


class _GatedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert, gates, head, bias, target, valid):
        ctx.save_for_backward(expert, gates, head, bias, target, valid)
        batch, topk, width = expert.shape
        sensors = head.shape[0]
        from .packing_kernel import pack_target_valid
        packed = pack_target_valid(target,valid,backend='tilelang')
        with torch.cuda.device(expert.device):
            cap = torch.cuda.get_device_capability(expert.device)
            if cap < (8, 0):
                raise RuntimeError('candidate loss kernel requires SM80 or newer')
            index = expert.device.index if expert.device.index is not None else torch.cuda.current_device()
            kernel = _build(batch, topk, width, sensors, index, cap)
            # TileLang returns a list for multiple out_idx values, whereas an
            # autograd.Function must return a tuple to attach its grad_fn.
            return tuple(kernel(expert.contiguous(), gates.contiguous(), head.contiguous(), bias.contiguous(), packed))

    @staticmethod
    def backward(ctx, grad_pred, grad_loss):
        expert, gates, head, bias, target, valid = ctx.saved_tensors
        if expert.device.type == 'cuda':
            if grad_pred is None:
                grad_pred = torch.zeros((expert.shape[0],head.shape[0]),dtype=expert.dtype,device=expert.device)
            if grad_loss is None:
                grad_loss = torch.zeros(expert.shape[0],dtype=expert.dtype,device=expert.device)
            from .gated_second_kernel import GatedVjp
            de,dg,dh,db = GatedVjp.apply(expert,gates,head,bias,target,valid,grad_pred,grad_loss,'tilelang')
            return de,dg,dh,db,None,None
        merged = (expert * gates[..., None]).sum(dim=1)
        pred = F.linear(merged, head, bias)
        residual = torch.where(valid[:, None], pred - torch.where(valid[:, None], target, pred.detach()), torch.zeros_like(pred))
        if grad_pred is None:
            grad_pred = torch.zeros_like(pred)
        if grad_loss is None:
            grad_loss = torch.zeros_like(pred[:, 0])
        safe_grad_loss = torch.where(valid,grad_loss,torch.zeros_like(grad_loss))
        d_pred = grad_pred + safe_grad_loss[:, None] * residual / head.shape[0]
        d_merged = d_pred @ head
        d_expert = d_merged[:, None, :] * gates[..., None]
        d_gates = (d_merged[:, None, :] * expert).sum(dim=-1)
        d_head = d_pred.transpose(0, 1) @ merged
        d_bias = d_pred.sum(dim=0)
        return d_expert, d_gates, d_head, d_bias, None, None


def gated_prediction_loss(expert, gates, head, bias, target, valid, *, backend='tilelang'):
    """Compute shared physical prediction and per-session loss; target detached."""
    if expert.ndim != 3:
        raise ValueError('expert must be [B,K,D]')
    batch, topk, width = expert.shape
    if min(batch, topk, width) < 1 or gates.shape != (batch, topk):
        raise ValueError('positive dimensions and gates[B,K] are required')
    if head.ndim != 2 or head.shape[0] < 1 or head.shape[1] != width:
        raise ValueError('head must be [P,D] with P > 0')
    if target.shape != (batch, head.shape[0]):
        raise ValueError('target must be [B,P]')
    if bias is not None and bias.shape != (head.shape[0],):
        raise ValueError('bias must be [P]')
    if valid.shape != (batch,) or valid.dtype != torch.bool or valid.device != expert.device:
        raise ValueError('valid must be bool[B] on expert device')
    floats = (gates, head, target) + (() if bias is None else (bias,))
    if not expert.is_floating_point() or any(x.dtype != expert.dtype or x.device != expert.device for x in floats):
        raise ValueError('float tensors must share dtype and device')
    if bias is None:
        bias = torch.zeros(head.shape[0], dtype=head.dtype, device=head.device)
    # An invalid session may carry NaNs; prevent 0*NaN from contaminating head
    # predictions and their higher-order derivatives before any matmul.
    expert = torch.where(valid[:, None, None], expert, torch.zeros_like(expert))
    gates = torch.where(valid[:, None], gates, torch.zeros_like(gates))
    if backend in ('eager', 'emulated'):
        if backend == 'emulated' and expert.device.type != 'cpu':
            raise ValueError('emulated is CPU only')
        pred = F.linear((expert * gates[..., None]).sum(dim=1), head, bias)
        safe_target = torch.where(valid[:, None], target.detach(), torch.zeros_like(pred))
        residual = torch.where(valid[:, None], pred - safe_target, torch.zeros_like(pred))
        return pred, .5 * residual.square().mean(dim=-1)
    if backend != 'tilelang':
        raise ValueError('unknown backend')
    if expert.device.type != 'cuda' or expert.dtype != torch.float32:
        raise ValueError('candidate gated loss kernel requires CUDA FP32 tensors')
    return _GatedLoss.apply(expert, gates, head, bias, target.detach(), valid)
