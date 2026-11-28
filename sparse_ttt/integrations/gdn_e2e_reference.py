"""Differentiable sparse-GDN research reference for the LingBot sidecar.

The externally-selected routes are the same `[B,T,K]` MoE indices/weights
used by the TTT sidecar.  The recurrent state is private to each session and
expert, `[B,E,H,H]`; at E=32,H=256, FP32 it is 8 MiB per layer/session,
matching the current TTT bank's 32*(128*256+256*128) FP32 elements.

This is a PyTorch reference, not the original dense GDN architecture, a fast
kernel, or a trained robot model.  Gated-delta writes and gradient-based
linear-state TTT writes are separate algorithms.  A caller supplies causal
events, values, and learned alpha/beta; none are inferred from a robot sensor.
"""

import torch
from torch import nn
import torch.nn.functional as F


def gdn_read(query, indices, gates, state, in_proj, out_proj):
    """Read selected linear state and combine in the original token order.

    query: [B,T,D]; indices/gates: [B,T,K]; state: [B,E,H,H];
    in_proj: [H,D]; out_proj: [D,H]. Output is [B,T,D].
    Continuous paths are differentiable through inputs, gates, state and both
    projections; indices are a fixed, discrete routing decision. Compute is
    intentionally FP32 for FP32 state and is not numerically identical to the
    separate BF16 inference-only TTT kernel.
    """
    if query.ndim != 3 or indices.ndim != 3 or gates.shape != indices.shape:
        raise ValueError('expected query [B,T,D] and route/gates [B,T,K]')
    if state.ndim != 4 or state.shape[-1] != state.shape[-2]:
        raise ValueError('state must be [B,E,H,H]')
    b, t, d = query.shape
    h = state.shape[-1]
    if indices.shape[:2] != (b, t) or state.shape[0] != b:
        raise ValueError('incompatible batch or token dimensions')
    if in_proj.shape != (h, d) or out_proj.shape != (d, h):
        raise ValueError('incompatible projections')
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError('indices must be int32 or int64')
    if any(x.device != state.device for x in (query, indices, gates, in_proj, out_proj)):
        raise ValueError('all inputs must be on the same device')
    k = F.linear(query.to(state.dtype), in_proj.to(state.dtype))
    batch_idx = torch.arange(b, device=state.device)[:, None, None]
    selected = state[batch_idx, indices.long()]
    read = torch.einsum('bth,btkhv->btkv', k, selected)
    combined = (read * gates.to(state.dtype).unsqueeze(-1)).sum(dim=2)
    return F.linear(combined, out_proj.to(state.dtype))


def gated_delta_update(state, keys, values, indices, alpha, beta, valid=None):
    """Functionally apply chronological, routed gated-delta writes.

    state [B,E,H,H], keys/values [B,T,H], route/alpha/beta [B,T,K],
    valid [B,T]. For selected slots, `Sbar=alpha*S`,
    `Snew=Sbar+beta*k outer (v-k @ Sbar)`. Unselected experts are unchanged.
    The same session's events are processed in token order; keys, values and
    gate values retain their autograd paths, and the state is never mutated.

    The caller must ensure distinct expert indices per *valid* token, as with
    top-k, plus finite valid inputs and alpha/beta in the intended range.
    Invalid tokens do not index their routes and may carry NaN payloads. This
    reference does not impose CPU synchronizations for value-range checks.
    """
    if state.ndim != 4 or state.shape[-1] != state.shape[-2]:
        raise ValueError('state must be [B,E,H,H]')
    if keys.ndim != 3 or values.shape != keys.shape or indices.ndim != 3:
        raise ValueError('keys/values [B,T,H], indices [B,T,K] required')
    b, t, h = keys.shape
    if state.shape[0] != b or state.shape[-1] != h or indices.shape[:2] != (b, t):
        raise ValueError('incompatible state, key or route dimensions')
    if alpha.shape != indices.shape or beta.shape != indices.shape:
        raise ValueError('alpha and beta must have shape [B,T,K]')
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError('indices must be int32 or int64')
    if valid is None:
        valid = torch.ones((b,t), dtype=torch.bool, device=state.device)
    if valid.shape != (b,t) or valid.dtype != torch.bool:
        raise ValueError('valid must be bool[B,T]')
    if any(x.device != state.device for x in (keys, values, indices, alpha, beta, valid)):
        raise ValueError('all inputs must be on the same device')
    batch_idx = torch.arange(b, device=state.device)[:, None]
    current = state
    for i in range(t):
        active = valid[:,i,None]
        safe_idx = torch.where(active, indices[:,i], torch.zeros_like(indices[:,i])).long()
        selected = current[batch_idx, safe_idx]
        mask = active[...,None,None]
        # Mask before arithmetic: invalid tokens may contain NaN/Inf.
        old = torch.where(mask, selected, torch.zeros_like(selected))
        key = torch.where(active, keys[:,i], torch.zeros_like(keys[:,i])).to(state.dtype)
        value = torch.where(active, values[:,i], torch.zeros_like(values[:,i])).to(state.dtype)
        a = torch.where(active, alpha[:,i], torch.zeros_like(alpha[:,i])).to(state.dtype)
        be = torch.where(active, beta[:,i], torch.zeros_like(beta[:,i])).to(state.dtype)
        decayed = a[...,None,None] * old
        prediction = torch.einsum('bh,bkhv->bkv', key, decayed)
        correction = key[:,None,:,None] * (value[:,None,:]-prediction)[:,:,None,:]
        updated = decayed + be[...,None,None]*correction
        delta = torch.where(mask, updated-old, torch.zeros_like(updated))
        scatter_index = safe_idx[...,None,None].expand_as(delta)
        current = current + torch.zeros_like(current).scatter_add(1, scatter_index, delta)
    return current


def gradient_state_update(loss, state, *, lr, create_graph=True):
    """Linear-state TTT ablation; NOT the native gated-delta update.

    `loss` must be a scalar computed from a complete network endpoint, not a
    layer-local surrogate.  `create_graph=True` retains the update's full
    outer meta-gradient, including mixed derivatives and Hessian-vector terms.
    """
    if loss.ndim != 0:
        raise ValueError('loss must be scalar')
    if not state.requires_grad:
        raise ValueError('state must participate in the differentiable forward')
    grad, = torch.autograd.grad(loss, state, create_graph=create_graph)
    return state - lr * grad


class NativeGDNEventProjector(nn.Module):
    """Random-initialized slow encoder for explicit physical feedback events.

    The LingBot-side caller supplies query vectors captured from a forward
    conditioned on the pre-action context and *actually executed* actions;
    feedback is the subsequently measured, time-aligned physical outcome.
    `feedback` and `feedback_mask` have exactly [B,T,P] shape: this component
    never repeats one global observation across unobserved action timesteps.
    The session / timestamp ordering and the correct input data mapping belong
    to the caller. This is an untrained experiment, not an estimator of forces.

    Selected indices are the original MoE top-k. Values are detached because
    real measurements are labels, while query, gates and projector parameters
    remain differentiable for an outer objective. Per-expert α and β are
    bounded by sigmoid, and keys are normalized. `forward` does not modify the
    state; call `write` to apply chronological native gated-delta updates.
    """
    def __init__(self, d, feedback_dim, h, experts, *, device=None,
                 dtype=torch.float32):
        super().__init__()
        if min(d, feedback_dim, h, experts) < 1:
            raise ValueError('projector dimensions must be positive')
        self.d, self.feedback_dim, self.h, self.experts = d, feedback_dim, h, experts
        # Include the observation mask explicitly, so missing channels differ
        # from genuine zero-valued force/position measurements.
        width = d + 2*feedback_dim
        kwargs = dict(device=device,dtype=dtype)
        self.key = nn.Linear(width,h,**kwargs)
        self.value = nn.Linear(width,h,**kwargs)
        self.alpha = nn.Linear(width,experts,**kwargs)
        self.beta = nn.Linear(width,experts,**kwargs)

    def forward(self, query, feedback, feedback_mask, indices, gates, valid=None):
        if query.ndim != 3 or query.shape[-1] != self.d:
            raise ValueError('query must be [B,T,D]')
        b,t,_ = query.shape
        if feedback.shape != (b,t,self.feedback_dim) or feedback_mask.shape != feedback.shape:
            raise ValueError('feedback and mask must be [B,T,P], aligned per token')
        if feedback_mask.dtype != torch.bool:
            raise ValueError('feedback_mask must be boolean')
        if indices.ndim != 3 or indices.shape[:2] != (b,t) or gates.shape != indices.shape:
            raise ValueError('indices/gates must be [B,T,K]')
        if indices.dtype not in (torch.int32,torch.int64):
            raise ValueError('indices must be integer')
        if valid is None:
            valid = torch.ones((b,t),dtype=torch.bool,device=query.device)
        if valid.shape != (b,t) or valid.dtype != torch.bool:
            raise ValueError('valid must be bool[B,T]')
        if any(x.device != query.device for x in (feedback,feedback_mask,indices,gates,valid)):
            raise ValueError('all event tensors must be on the same device')
        active = valid & feedback_mask.any(dim=-1)
        observed = feedback_mask & active.unsqueeze(-1)
        active_routes = active.unsqueeze(-1)
        duplicate = ((indices[...,None,:] == indices[...,:,None]) &
                     ~torch.eye(indices.shape[-1], dtype=torch.bool, device=indices.device))
        # Reference path intentionally performs a host-visible status check;
        # this synchronization is included in any measured event-write time.
        bad = torch.stack((
            ((~torch.isfinite(feedback)) & observed).any(),
            ((~torch.isfinite(query)) & active.unsqueeze(-1)).any(),
            ((~torch.isfinite(gates)) & active_routes).any(),
            (((indices < 0) | (indices >= self.experts)) & active_routes).any(),
            (duplicate & active[...,None,None]).any(),
        )).any()
        if bool(bad):
            raise ValueError('valid event contains non-finite values, invalid or duplicate expert indices')
        # Mask before arithmetic; unavailable feedback is never a valid label.
        y = torch.where(observed,feedback.detach(),torch.zeros_like(feedback))
        q = torch.where(active.unsqueeze(-1),query,torch.zeros_like(query))
        feature = torch.cat((q.to(self.key.weight.dtype), y.to(self.key.weight.dtype),
                             observed.to(self.key.weight.dtype)), dim=-1)
        keys = F.normalize(self.key(feature),dim=-1,eps=1e-6)
        values = self.value(feature)
        safe_idx = torch.where(active.unsqueeze(-1),indices,torch.zeros_like(indices)).long()
        # Original gates are still continuous and influence the write strength;
        # sigmoid keeps beta within the conventional [0,1] range.
        safe_gates = torch.where(active.unsqueeze(-1),gates,torch.zeros_like(gates))
        alpha = torch.sigmoid(self.alpha(feature).gather(-1,safe_idx))
        beta = torch.sigmoid(self.beta(feature).gather(-1,safe_idx)+safe_gates.to(feature.dtype))
        return keys, values, alpha, beta, active

    def write(self, state, query, feedback, feedback_mask, indices, gates, valid=None):
        if state.ndim != 4 or state.shape[1:] != (self.experts,self.h,self.h):
            raise ValueError('state differs from event projector expert domain')
        keys, values, alpha, beta, active = self(query,feedback,feedback_mask,indices,gates,valid)
        return gated_delta_update(state,keys,values,indices,alpha,beta,active)
