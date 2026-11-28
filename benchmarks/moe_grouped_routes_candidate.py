"""Stable one-pass routing candidate for a differentiable LingBot MoE.

This independent reference retains the sparse per-expert GEMMs, BF16
rounding order and FP32 final accumulation of the instrumented benchmark.
Instead of 32 GPU ``nonzero()`` calls, it stable-sorts flattened route slots
and transfers one fixed-length vector of expert counts to the host. The
count transfer synchronizes; sorting/allocator implementations may entail
additional synchronizations, so the exact count requires profiling.

Preconditions: integer IDs are in the expert range; each token's top-k IDs
are distinct; all tensors are on one device. The source of routing is the
trusted LingBot top-k. This prototype is not a production fused kernel.
"""
import torch
from torch.nn import functional as F


def grouped_routes_forward(experts, *, routing_weights, selected_experts, hidden_states):
    if hidden_states.ndim!=2 or selected_experts.ndim!=2 or routing_weights.shape!=selected_experts.shape:
        raise ValueError('expected hidden[N,D], indices/gates[N,K]')
    n,d=hidden_states.shape
    e,h,wd=experts.gate_proj.shape
    if wd!=d or experts.up_proj.shape!=(e,h,d) or experts.down_proj.shape!=(e,d,h) or selected_experts.shape[0]!=n:
        raise ValueError('incompatible expert or route dimensions')
    if selected_experts.dtype not in (torch.int32,torch.int64):
        raise ValueError('selected expert IDs must be integers')
    if any(x.device!=hidden_states.device for x in (selected_experts,routing_weights,experts.gate_proj,experts.up_proj,experts.down_proj)):
        raise ValueError('all tensors must share a device')
    k=selected_experts.shape[1]
    flat=selected_experts.reshape(-1).long()
    # Flattening in token/slot order + stable expert sort reproduces the order
    # of `(selected_experts == expert).nonzero()` used by the reference.
    order=torch.argsort(flat,stable=True)
    rows=torch.div(order,k,rounding_mode='floor')
    slots=torch.remainder(order,k)
    counts=torch.zeros(e,device=flat.device,dtype=torch.int32)
    counts=counts.scatter_add(0,flat,torch.ones_like(flat,dtype=counts.dtype))
    # One explicit transfer for the entire MoE group, not one per expert.
    host_counts=counts.cpu().tolist()
    result=torch.zeros_like(hidden_states,dtype=torch.float32)
    start=0
    for expert,count in enumerate(host_counts):
        end=start+count
        if count:
            row=rows[start:end]; slot=slots[start:end]
            x=hidden_states.index_select(0,row)
            gate=F.linear(x,experts.gate_proj[expert]); up=F.linear(x,experts.up_proj[expert])
            hidden=F.silu(gate)*up
            hidden=hidden*routing_weights[row,slot,None].to(hidden.dtype)
            out=F.linear(hidden,experts.down_proj[expert])
            result=result.index_add(0,row,out.float())
        start=end
    return result.to(hidden_states.dtype)
