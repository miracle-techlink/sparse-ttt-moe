"""Experimental sparse grouped MoE using device-side route packing.

This research candidate requires torch._grouped_mm; it is not installed into
LingBot. Exact original top-k indices and gates are inputs, and weights are
not expanded per token. The Torch 2.9 meta checks require BF16 grouped GEMM.
Its actual device support, numerical properties and higher-order gradients
must be tested before use. Routes must be trusted top-k output in [0,E).
"""
import torch
import torch.nn.functional as F


def pack_routes(indices, experts):
    """Sort [T,K] routes and create fixed-shape int32 GPU offsets without item().

    Returns route permutation, sorted token IDs and cumulative expert counts.
    Invalid/hostile indices may trigger asynchronous device errors. The caller
    owns route validation and T*K must fit in int32.
    """
    if indices.ndim != 2 or indices.dtype not in (torch.int32,torch.int64):
        raise ValueError('indices must be int32/int64 [T,K]')
    t,k=indices.shape
    if experts < 1 or t < 1 or k < 1 or t*k > 2147483647:
        raise ValueError('invalid number of tokens, experts or routes')
    flat=indices.reshape(-1).to(torch.int64)
    order=torch.argsort(flat,stable=True)
    counts=torch.zeros(experts,device=indices.device,dtype=torch.int32)
    counts=counts.scatter_add(0,flat,torch.ones_like(flat,dtype=torch.int32))
    offs=counts.cumsum(0,dtype=torch.int32)
    token_ids=torch.div(order,k,rounding_mode='floor')
    return order,token_ids,offs


def grouped_moe(hidden, indices, routing_weights, gate_proj, up_proj, down_proj):
    """Compute sparse experts and differentiably restore original token order.

    Inputs use the LingBot convention: [T,D], [T,K], [E,H,D] and [E,D,H].
    Route weights are applied to the BF16 activation BEFORE down projection;
    expert contributions are reduced in FP32 before returning hidden.dtype.
    No Python loop scales with expert count. Expert offsets remain on device.
    All operands should be finite for selected routes; unselected experts are
    intended to be skipped by grouped GEMM, which must be tested on device.
    """
    if hidden.ndim!=2 or indices.ndim!=2 or routing_weights.shape!=indices.shape:
        raise ValueError('expected hidden[T,D] and indices/gates[T,K]')
    t,d=hidden.shape
    if indices.shape[0]!=t or gate_proj.ndim!=3 or up_proj.shape!=gate_proj.shape:
        raise ValueError('incompatible route or expert matrices')
    e,h,wd=gate_proj.shape
    if wd!=d or down_proj.shape!=(e,d,h):
        raise ValueError('incompatible expert matrix dimensions')
    if any(x.device!=hidden.device for x in (indices,routing_weights,gate_proj,up_proj,down_proj)):
        raise ValueError('all tensors must share one device')
    order,rows,offs=pack_routes(indices,e)
    packed=hidden.index_select(0,rows)
    gate=F.silu(torch._grouped_mm(packed,gate_proj.transpose(1,2),offs))
    up=torch._grouped_mm(packed,up_proj.transpose(1,2),offs)
    weights=routing_weights.reshape(-1).index_select(0,order)
    activation=(gate*up)*weights[:,None].to(gate.dtype)
    out=torch._grouped_mm(activation,down_proj.transpose(1,2),offs)
    result=torch.zeros((t,d),device=hidden.device,dtype=torch.float32)
    return result.index_add(0,rows,out.float()).to(hidden.dtype)
