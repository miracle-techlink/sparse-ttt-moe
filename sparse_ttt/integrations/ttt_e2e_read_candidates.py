"""Experimental differentiable reads for profiling, not production defaults.

Both functions preserve the original token routed tanh-MLP semantics and allow
first and second derivatives. They are candidate implementations: use only
after correctness, hardware shape and task-specific latency/memory evaluation.
"""
import torch
from torch.utils.checkpoint import checkpoint

from .lingbot_e2e_reference import token_routed_read


def token_routed_read_checkpointed(query, indices, gates, w1, w2, *, chunk=8):
    """Recompute each token chunk during backward to avoid saving gathers.

    Non-reentrant checkpoint supports torch.autograd.grad and higher-order
    derivatives. It intentionally trades extra recomputation and launches for
    lower saved-intermediate memory; no inference speedup is assumed.
    """
    if not isinstance(chunk,int) or chunk<1:
        raise ValueError('chunk must be a positive integer')
    if query.ndim!=3 or query.shape[1]<1:
        raise ValueError('query must be a non-empty [B,T,D] tensor')
    outputs=[]
    for start in range(0,query.shape[1],chunk):
        args=(query[:,start:start+chunk], indices[:,start:start+chunk],
              gates[:,start:start+chunk], w1,w2)
        if torch.is_grad_enabled() and any(t.requires_grad for t in (args[0],args[2],w1,w2)):
            out=checkpoint(token_routed_read,*args,use_reentrant=False)
        else:
            out=token_routed_read(*args)
        outputs.append(out)
    return torch.cat(outputs,dim=1)


def token_routed_read_dense(query, indices, gates, w1, w2):
    """Compute all experts with batched matmul and mask to the routed output.

    Avoids materializing per-token expert weight copies, at the price of doing
    arithmetic on all experts. Requires finite queries/gates and finite states
    for selected experts; selected-input intermediate values and derivatives
    must be representable for a finite result. Violations of finite inputs and
    selected state are detected by an asynchronous device assertion (which may
    invalidate the CUDA context); callers should validate at state boundaries.
    Inactive expert states may be non-finite. Query rows are zeroed *per token*
    for unselected experts before matmul, so an unselected pair cannot overflow
    or propagate NaN solely because that expert is active for another token.
    """
    if query.ndim!=3 or indices.ndim!=3 or gates.shape!=indices.shape:
        raise ValueError('expected query[B,T,D] and indices/gates[B,T,K]')
    B,T,D=query.shape
    if w1.ndim!=4 or w2.ndim!=4 or indices.shape[:2]!=(B,T):
        raise ValueError('incompatible state or route shapes')
    b,E,d,H=w1.shape
    if (b,d)!=(B,D) or w2.shape!=(B,E,H,D):
        raise ValueError('incompatible state dimensions')
    if indices.dtype not in (torch.int32,torch.int64):
        raise ValueError('indices must be integer')
    if any(x.device!=query.device for x in (indices,gates,w1,w2)):
        raise ValueError('routed tensors must share device')
    ids=indices.long()
    selected=torch.zeros((B,T,E),device=query.device,dtype=torch.bool)
    selected=selected.scatter(2,ids,True).transpose(1,2)
    active=selected.any(dim=2)
    safe1=torch.where(active[:,:,None,None],w1,torch.zeros((),device=w1.device,dtype=w1.dtype))
    safe2=torch.where(active[:,:,None,None],w2,torch.zeros((),device=w2.device,dtype=w2.dtype))
    q=query.to(w1.dtype)
    finite = torch.isfinite(q).all() & torch.isfinite(gates).all() & torch.isfinite(safe1).all() & torch.isfinite(safe2).all()
    torch._assert_async(finite, 'dense TTT read requires finite queries, gates and selected states')
    pair_query=torch.where(selected[:,:,:,None],q[:,None,:,:],torch.zeros((),device=q.device,dtype=q.dtype))
    hidden=torch.tanh(torch.matmul(pair_query,safe1))
    values=torch.matmul(hidden,safe2)  # [B,E,T,D]
    values=torch.where(selected[:,:,:,None],values,torch.zeros((),device=values.device,dtype=values.dtype))
    dense_gates=torch.zeros((B,T,E),device=query.device,dtype=values.dtype)
    dense_gates=dense_gates.scatter_add(2,ids,gates.to(values.dtype))
    return (values*dense_gates.transpose(1,2).unsqueeze(-1)).sum(dim=1)
