"""Opaque, inference-only direct routed read for torch.compile experiments.

The operation is deliberately internal to this prototype.  Routes are checked
on the device even though the LingBot hook produces them from top-k; this
prevents arbitrary callers from causing out-of-bounds reads.  It has no
backward registration and must never be treated as a training operator.
"""
import torch


@torch.library.custom_op('sparse_ttt::_token_routed_read', mutates_args=(), device_types='cuda')
def _token_routed_read_op(q: torch.Tensor, indices: torch.Tensor, gates: torch.Tensor,
                          w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    from .token_routed_read import token_routed_read
    return token_routed_read(q, indices, gates, w1, w2, trusted_route=False)


@_token_routed_read_op.register_fake
def _token_routed_read_fake(q, indices, gates, w1, w2):
    # Shape checks must also hold during fake tensor tracing; actual dtype,
    # device and route checks are performed by the real implementation.
    if q.ndim != 3 or indices.ndim != 3 or gates.ndim != 3 or w1.ndim != 4 or w2.ndim != 4:
        raise ValueError('invalid routed read rank')
    torch._check(q.shape[0] == indices.shape[0])
    torch._check(q.shape[1] == indices.shape[1])
    torch._check(indices.shape[0] == gates.shape[0])
    torch._check(indices.shape[1] == gates.shape[1])
    torch._check(indices.shape[2] == gates.shape[2])
    torch._check(w1.shape[0] == q.shape[0])
    torch._check(w1.shape[2] == q.shape[2])
    torch._check(w2.shape[0] == w1.shape[0])
    torch._check(w2.shape[1] == w1.shape[1])
    torch._check(w2.shape[2] == w1.shape[3])
    torch._check(w2.shape[3] == w1.shape[2])
    return q.new_empty(q.shape, dtype=torch.float32)


def token_routed_read_op(q, indices, gates, w1, w2):
    """Opaque direct read with safe route checks, no training support."""
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q,gates,w1,w2)):
        raise RuntimeError('opaque routed read is inference-only')
    return _token_routed_read_op(q, indices, gates, w1, w2)
