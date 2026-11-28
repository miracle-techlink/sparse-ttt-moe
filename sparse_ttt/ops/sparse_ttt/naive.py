"""Functional reference for a physical-feedback sparse TTT update.

The inner loss is joint over all selected experts in a session, not a sum of
independent expert losses. Everything here uses ordinary differentiable torch
ops: differentiating through the returned gradients yields an outer VJP.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def physical_inner_grads(q, w1, w2, gates, head_weight, head_bias, target, valid):
    """Return (prediction, per_session_loss, d_w1, d_w2).

    q: [B,D], w1: [B,K,D,H], w2: [B,K,H,D], gates: [B,K],
    head_weight: [S,D], head_bias: [S] or None, target: [B,S],
    valid: bool [B]. `target` is stop-gradient supervision. Loss is
    0.5 * mean_s((prediction - target)^2), summed over neither B nor K.

    Non-consumed lanes are zeroed before arithmetic, so NaN values in masked
    fast weights, query, gates, or target cannot contaminate valid lanes.
    """
    if q.ndim != 2 or w1.ndim != 4 or w2.ndim != 4 or gates.ndim != 2:
        raise ValueError('expected q[B,D], w1[B,K,D,H], w2[B,K,H,D], gates[B,K]')
    b, k, d, h = w1.shape
    if (q.shape != (b, d) or w2.shape != (b, k, h, d) or gates.shape != (b, k)
            or head_weight.ndim != 2 or head_weight.shape[1] != d):
        raise ValueError('incompatible expert or head shapes')
    s = head_weight.shape[0]
    if s < 1 or target.shape != (b, s) or (head_bias is not None and head_bias.shape != (s,)):
        raise ValueError('incompatible target or bias shape')
    if valid.shape != (b,) or valid.dtype != torch.bool or valid.device != q.device:
        raise ValueError('valid must be boolean [B] on query device')
    mask1 = valid[:, None]
    mask4 = valid[:, None, None, None]
    x = torch.where(mask1, q, torch.zeros_like(q))
    a = torch.where(mask4, w1, torch.zeros_like(w1))
    c = torch.where(mask4, w2, torch.zeros_like(w2))
    g = torch.where(mask1, gates, torch.zeros_like(gates))
    u = torch.einsum('bd,bkdh->bkh', x, a)
    hvalue = torch.tanh(u)
    expert = torch.einsum('bkh,bkhd->bkd', hvalue, c)
    merged = (expert * g.unsqueeze(-1)).sum(dim=1)
    prediction = F.linear(merged, head_weight, head_bias)
    # A detached copy of prediction makes the value zero but creates a
    # spurious nonzero Hessian for invalid lanes. Mask the residual itself.
    safe_target = torch.where(mask1, target.detach(), torch.zeros_like(target))
    residual = torch.where(mask1, prediction - safe_target, torch.zeros_like(prediction))
    loss = 0.5 * residual.square().mean(dim=-1)
    upstream = (residual / s) @ head_weight
    expert_upstream = g.unsqueeze(-1) * upstream.unsqueeze(1)
    grad_w2 = hvalue.unsqueeze(-1) * expert_upstream.unsqueeze(-2)
    grad_h = torch.einsum('bkd,bkhd->bkh', expert_upstream, c)
    grad_u = grad_h * (1 - hvalue.square())
    grad_w1 = x[:, None, :, None] * grad_u[:, :, None, :]
    return prediction, loss, grad_w1, grad_w2


def physical_update(q, w1, w2, gates, head_weight, head_bias, target, valid, lr):
    """One simultaneous gradient step from the state at the event boundary."""
    prediction, loss, grad1, grad2 = physical_inner_grads(
        q, w1, w2, gates, head_weight, head_bias, target, valid)
    return w1 - lr * grad1, w2 - lr * grad2, prediction, loss


def physical_update_frozen_chunk(q, w1, w2, gates, head_weight, head_bias, target, valid, lr):
    """Update once from a sum of event losses evaluated at chunk-start state.

    All events share the same selected expert slots in this minimal reference:
    q[B,T,D], gates[B,T,K], target[B,T,S], valid[B,T]. Distinct, potentially
    varying expert IDs need a separate session-and-expert scatter reduction.
    This is NOT identical to sequential updates in general, even when T=2.
    """
    if q.ndim != 3 or gates.ndim != 3 or target.ndim != 3 or valid.ndim != 2:
        raise ValueError('expected q[B,T,D], gates[B,T,K], target[B,T,S], valid[B,T]')
    b, t, d = q.shape
    if t < 1 or w1.ndim != 4 or w2.ndim != 4:
        raise ValueError('positive T and rank-4 fast weights required')
    _, k, wd, h = w1.shape
    if (w1.shape[0] != b or wd != d or w2.shape != (b, k, h, d)
            or gates.shape != (b, t, k) or target.shape[:2] != (b, t)
            or valid.shape != (b, t)):
        raise ValueError('incompatible chunk dimensions')
    flat_w1 = w1[:, None].expand(-1, t, -1, -1, -1).reshape(b*t, k, d, h)
    flat_w2 = w2[:, None].expand(-1, t, -1, -1, -1).reshape(b*t, k, h, d)
    pred, loss, grad1, grad2 = physical_inner_grads(
        q.reshape(b*t,d), flat_w1, flat_w2, gates.reshape(b*t,k), head_weight,
        head_bias, target.reshape(b*t,-1), valid.reshape(b*t))
    grad1 = grad1.reshape(b,t,k,d,h).sum(dim=1)
    grad2 = grad2.reshape(b,t,k,h,d).sum(dim=1)
    return w1 - lr*grad1, w2 - lr*grad2, pred.reshape(b,t,-1), loss.reshape(b,t)
