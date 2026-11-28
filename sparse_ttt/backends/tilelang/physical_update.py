"""Analytic selected-expert physical TTT update with routed TileLang BMMs.

This is a multi-kernel candidate, not a single fused kernel. Matmuls and
outer products use routed_bmm; tanh/slope, gated prediction/loss, residual
head backprojection, slope product and state subtraction have separate
TileLang kernels. Candidate mask, packing and dtype-cast kernels are used;
allocation/launch orchestration and some state handling still use PyTorch.
Ordinary and selected second CUDA VJPs are TileLang candidates; CUDA third
derivatives are explicitly unsupported. Limited A100 verification is documented in reports.
It never invokes autograd.grad to
calculate the inner gradient. The explicit analytic graph is differentiable,
so a caller can obtain an outer VJP through the update.

The TileLang backend supports FP16/BF16 matmuls; every matmul's inputs are
cast to compute_dtype and its result is cast back to the state dtype. This is
an approximate mixed-precision execution, NOT numerically identical to the
existing mixed-precision expert_read path, which keeps tanh in compute dtype.
A100 checks cover a limited set of synthetic configurations; see the profiling reports.
"""
from __future__ import annotations

import torch

from .autograd import routed_bmm
from .state_update_kernel import selected_state_update
from .tanh_grad_kernel import tanh_and_slope
from .gated_loss_kernel import gated_prediction_loss
from .pointwise_kernel import gradient_product
from .physical_backprojection_kernel import physical_backprojection
from .packing_kernel import mask_physical_inputs, cast_float


def physical_inner_grads_tiled(q, w1, w2, gates, head_weight, head_bias,
                               target, valid, *, backend='tilelang',
                               compute_dtype=None):
    """Physical prediction, per-session loss and explicit fast-weight grads.

    q [B,D], w1 [B,K,D,H], w2 [B,K,H,D], gates [B,K], head [P,D],
    target [B,P], valid bool [B]. All float inputs must have one dtype/device.
    The physical target is detached; invalid lanes are masked before products,
    may contain NaNs, have zero loss and gradients, and predict head bias.
    For CPU calculus tests use backend='emulated' and compute_dtype=None.
    Selected slots must already be associated with the correct session/expert;
    actual routing, scatter, episode/version checks are handled by the caller.
    """
    if backend not in ('tilelang', 'emulated', 'eager'):
        raise ValueError("backend must be 'tilelang', 'emulated' or 'eager'")
    if q.ndim != 2 or w1.ndim != 4 or w2.ndim != 4 or gates.ndim != 2:
        raise ValueError('expected q[B,D], w1[B,K,D,H], w2[B,K,H,D], gates[B,K]')
    batch, topk, width, hidden = w1.shape
    if min(batch, topk, width, hidden) <= 0:
        raise ValueError('all dimensions must be positive')
    if q.shape != (batch, width) or w2.shape != (batch, topk, hidden, width) or gates.shape != (batch, topk):
        raise ValueError('incompatible expert dimensions')
    if head_weight.ndim != 2 or head_weight.shape[0] < 1 or head_weight.shape[1] != width:
        raise ValueError('head_weight must be [P,D] with P > 0')
    sensor_dim = head_weight.shape[0]
    if target.shape != (batch, sensor_dim) or (head_bias is not None and head_bias.shape != (sensor_dim,)):
        raise ValueError('target/head bias shape mismatch')
    if valid.shape != (batch,) or valid.dtype != torch.bool or valid.device != q.device:
        raise ValueError('valid must be boolean [B] on query device')
    floats = (w1, w2, gates, head_weight, target) + (() if head_bias is None else (head_bias,))
    if not q.is_floating_point() or any(x.dtype != q.dtype or x.device != q.device for x in floats):
        raise ValueError('float inputs must have the same real dtype and device')
    if compute_dtype not in (None, torch.float16, torch.bfloat16):
        raise ValueError('compute_dtype must be None, float16 or bfloat16')
    if backend == 'tilelang' and q.device.type != 'cuda':
        raise ValueError('tilelang requires CUDA; no implicit fallback')
    if backend == 'emulated' and q.device.type != 'cpu':
        raise ValueError('emulated backend is CPU-only')
    matmul_dtype = compute_dtype or q.dtype
    if backend == 'tilelang' and matmul_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError('tilelang BMM requires FP16/BF16 compute_dtype')

    x, a, b, gate = mask_physical_inputs(q,w1,w2,gates,valid,backend=backend)
    routes = batch * topk
    # This is one independent matrix per (session, expert), never a shared
    # state across sessions. The casts are explicit and part of the algorithm.
    def mm(left, right):
        left, right = cast_float(left,matmul_dtype,backend=backend), cast_float(right,matmul_dtype,backend=backend)
        out = torch.bmm(left, right) if backend == 'eager' else routed_bmm(left, right, backend=backend)
        return cast_float(out,q.dtype,backend=backend)

    xr = x[:, None, :].expand(-1, topk, -1).reshape(routes, 1, width)
    ar = a.reshape(routes, width, hidden)
    br = b.reshape(routes, hidden, width)
    h, slope = tanh_and_slope(mm(xr, ar), backend=backend)
    output = mm(h, br).reshape(batch, topk, width)
    prediction, loss = gated_prediction_loss(output, gate, head_weight, head_bias, target,
                                             valid, backend=backend)
    # One shared residual couples all selected experts. Do not separately
    # compute expert-wise losses. The head path stays in q/state precision.
    expert_upstream = physical_backprojection(prediction, head_weight, gate, target,
                                               valid, backend=backend).reshape(routes, 1, width)
    grad_b = mm(h.transpose(1, 2), expert_upstream).reshape(batch, topk, hidden, width)
    grad_h = mm(expert_upstream, br.transpose(1, 2))
    grad_pre = gradient_product(grad_h, slope, backend=backend)
    grad_a = mm(xr.transpose(1, 2), grad_pre).reshape(batch, topk, width, hidden)
    return prediction, loss, grad_a, grad_b


def physical_update_tiled(q, w1, w2, gates, head_weight, head_bias, target,
                          valid, lr, *, backend='tilelang', compute_dtype=None):
    """Apply one simultaneous inner update to selected expert slots.

    A differentiable lr tensor is supported. Invalid slots are returned
    unchanged, including NaN payloads. No scatter into the full expert pool.
    """
    prediction, loss, grad1, grad2 = physical_inner_grads_tiled(
        q, w1, w2, gates, head_weight, head_bias, target, valid,
        backend=backend, compute_dtype=compute_dtype)
    next1, next2 = selected_state_update(w1, grad1, w2, grad2, lr, backend=backend)
    return next1, next2, prediction, loss
