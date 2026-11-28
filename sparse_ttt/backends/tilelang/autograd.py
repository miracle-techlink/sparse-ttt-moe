"""Per-route TileLang matmul and explicit autograd composition.

The 'emulated' path is CPU-only and exists to test the wrapper's calculus; it
does not exercise TileLang. 'tilelang' requires CUDA and has no fallback. An
inner gradient obtained with create_graph=True can be differentiated through
this operation. Limited A100 forward, gradient and HVP checks are documented in reports.
"""

from __future__ import annotations

import torch


def _check_inputs(a: torch.Tensor, b: torch.Tensor) -> None:
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("routed_bmm inputs must be torch tensors")
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("routed_bmm expects A=[R,M,K], B=[R,K,N]")
    if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise ValueError("routed_bmm route or inner dimensions do not match")
    if any(dim <= 0 for dim in (*a.shape, *b.shape)):
        raise ValueError("routed_bmm requires nonempty dimensions")
    if a.dtype != b.dtype or a.device != b.device:
        raise ValueError("routed_bmm operands must have the same dtype and device")
    if not a.is_floating_point():
        raise ValueError("routed_bmm supports real floating-point tensors only")


def _raw_bmm(a: torch.Tensor, b: torch.Tensor, backend: str) -> torch.Tensor:
    # Function.forward runs without graph recording. Detaching is explicit to
    # satisfy the raw kernel's safety guard; saved inputs remain attached.
    a, b = a.detach(), b.detach()
    if backend == "emulated":
        return torch.bmm(a, b)
    if backend == "tilelang":
        from .matmul_kernel import tilelang_bmm
        return tilelang_bmm(a, b)
    raise ValueError(f"unknown backend: {backend}")


class _RecursiveBmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, backend: str):
        ctx.save_for_backward(a, b)
        ctx.backend = backend
        return _raw_bmm(a, b, backend)

    @staticmethod
    def backward(ctx, grad_output):
        a, b = ctx.saved_tensors
        # Applying this same Function to the products preserves an autograd
        # graph when create_graph=True. Copies/transposes are real overhead.
        da = (_RecursiveBmm.apply(grad_output, b.transpose(1, 2), ctx.backend)
              if ctx.needs_input_grad[0] else None)
        db = (_RecursiveBmm.apply(a.transpose(1, 2), grad_output, ctx.backend)
              if ctx.needs_input_grad[1] else None)
        return da, db, None


def routed_bmm(a: torch.Tensor, b: torch.Tensor, *, backend: str = "tilelang") -> torch.Tensor:
    """Calculate independent A[r] @ B[r] for already packed (session, expert).

    Dense last-two-dimension transposes are read directly by TileLang; other
    noncontiguous layouts are materialized and the cost is included.
    The caller owns route grouping and state/version correctness.
    'emulated' is an explicit CPU-only calculus test, never a GPU fallback.
    """
    _check_inputs(a, b)
    if backend == "emulated":
        if a.device.type != "cpu":
            raise ValueError("emulated backend is CPU-only, not a GPU fallback")
        return _RecursiveBmm.apply(a, b, backend)
    if backend != "tilelang":
        raise ValueError("backend must be 'tilelang' or 'emulated'")
    if a.device.type != "cuda":
        raise ValueError("tilelang backend requires CUDA; no implicit fallback")
    if a.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("tilelang backend only supports matching FP16/BF16 tensors")
    return _RecursiveBmm.apply(a, b, backend)


def expert_read(query: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
                gates: torch.Tensor, *, backend: str = "tilelang",
                compute_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Apply tanh fast experts and combine routes; supports outer autograd.

    query [B,D]; w1 [B,K,D,H]; w2 [B,K,H,D]; gates [B,K]. The
    selected weights must already belong to the correct session and version.
    This is a composition of two TileLang BMMs and PyTorch operations, NOT a
    fused TTT/MoE kernel. FP32 fast state may be cast to BF16/FP16 for BMM.
    """
    if query.ndim != 2 or w1.ndim != 4 or w2.ndim != 4 or gates.ndim != 2:
        raise ValueError("expert_read expects query[B,D], w1[B,K,D,H], w2[B,K,H,D], gates[B,K]")
    batch, topk, width, hidden = w1.shape
    if (query.shape != (batch, width) or w2.shape != (batch, topk, hidden, width)
            or gates.shape != (batch, topk)):
        raise ValueError("expert_read dimensions do not match")
    if any(x.device != query.device for x in (w1, w2, gates)):
        raise ValueError("expert_read tensors must be on the same device")
    if any(x.dtype != query.dtype for x in (w1, w2, gates)):
        raise ValueError("expert_read inputs must have the same dtype")
    if compute_dtype is not None and compute_dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("compute_dtype must be None, torch.float16 or torch.bfloat16")
    q = query[:, None, :].expand(-1, topk, -1).reshape(batch * topk, 1, width)
    a = w1.reshape(batch * topk, width, hidden)
    b = w2.reshape(batch * topk, hidden, width)
    if compute_dtype is not None:
        q, a, b = q.to(compute_dtype), a.to(compute_dtype), b.to(compute_dtype)
    hidden_value = torch.tanh(routed_bmm(q, a, backend=backend))
    y = routed_bmm(hidden_value, b, backend=backend)
    return (y.reshape(batch, topk, width).to(query.dtype) * gates.unsqueeze(-1)).sum(dim=1)
