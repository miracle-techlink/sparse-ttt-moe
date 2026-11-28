"""Batched all-expert MoE candidate for independent A100 experiments.

This computes every expert, then masks inactive route slots *before* each
expert's down projection; it trades roughly E/K times more dense GEMM work
for fewer launches/host synchronizations. It never materializes weights per
token. This is a reference candidate, not enabled by the LingBot benchmark.
Selected expert IDs must be distinct within each token (as for top-k).
Weights must all be finite: by default this is checked on every call. A
caller can use finite_weights_validated=True only if the exact immutable
weights were checked separately and have not changed since that check.
"""
import torch
from torch.nn import functional as F


def validate_finite_weights(experts):
    """Reject any non-finite expert parameter; performs a host-visible sync."""
    weights=(experts.gate_proj,experts.up_proj,experts.down_proj)
    status=torch.stack([torch.isfinite(weight).all() for weight in weights]).all()
    if not bool(status):
        raise ValueError('all expert weights must be finite')


def all_experts_forward(experts, *, routing_weights, selected_experts, hidden_states,
                        finite_weights_validated=False):
    if hidden_states.ndim != 2 or selected_experts.ndim != 2 or routing_weights.shape != selected_experts.shape:
        raise ValueError('expected hidden[N,D], indices/gates[N,K]')
    n,d=hidden_states.shape
    e,h,weight_d=experts.gate_proj.shape
    if d!=weight_d or selected_experts.shape[0]!=n or experts.up_proj.shape!=(e,h,d) or experts.down_proj.shape!=(e,d,h):
        raise ValueError('incompatible expert or route dimensions')
    if selected_experts.dtype not in (torch.int32,torch.int64):
        raise ValueError('indices must be integers')
    if not finite_weights_validated:
        validate_finite_weights(experts)
    # The real top-k routes are unique; scatter_add also supplies a gradient to
    # every selected routing weight and performs no host-side token grouping.
    route=hidden_states.new_zeros((n,e)).scatter_add(1,selected_experts.long(),routing_weights.to(hidden_states.dtype))
    selected=torch.zeros((n,e),dtype=torch.bool,device=hidden_states.device)
    selected=selected.scatter(1,selected_experts.long(),True)
    # Mask *before* all matmuls: an inactive expert must never evaluate a
    # non-finite / enormous input merely to be subsequently multiplied by 0.
    # This allocates masked activations, not per-token copies of expert weights.
    x=torch.where(selected.transpose(0,1).unsqueeze(-1),
                  hidden_states.unsqueeze(0),torch.zeros((),dtype=hidden_states.dtype,device=hidden_states.device))
    first_gate=torch.bmm(x,experts.gate_proj.transpose(1,2))
    first_up=torch.bmm(x,experts.up_proj.transpose(1,2))
    hidden=F.silu(first_gate)*first_up
    hidden=hidden*route.transpose(0,1).unsqueeze(-1)
    outputs=torch.bmm(hidden,experts.down_proj.transpose(1,2))
    return outputs.float().sum(dim=0).to(hidden_states.dtype)
