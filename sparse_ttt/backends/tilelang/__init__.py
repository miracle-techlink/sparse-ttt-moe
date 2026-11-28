"""Experimental TileLang compute primitives; no implicit eager fallback.

Only route-local matrix multiplications use TileLang. Routing, tanh, weighted
reduction, fast-state writes and physical feedback loss remain in PyTorch.
This candidate has not yet been compiled or verified on a CUDA GPU.
"""

from .autograd import expert_read, routed_bmm

__all__ = ["expert_read", "routed_bmm"]
