"""Experimental TileLang-only batched GEMM forward, not a training API.

The semantic contract is Y[r] = A[r] @ B[r], with *distinct* B for each
route. Inputs are positive-sized CUDA FP16/BF16 tensors, and the
accumulator is FP32. TileLang masks out-of-range tile loads and stores, eliminating
host-framework padding, allocation and output slicing. Route packing,
masking, expert update, gradients and higher-order derivatives are deliberately
outside this function. This remains a research prototype; verify numerics for each target workload.

This low-level entry point intentionally rejects tensors with requires_grad:
callers must not silently cut off autograd. A proper custom-autograd wrapper
may explicitly call it with detached inputs in forward and implement all
required derivative paths itself. Importing this module on a CPU-only machine
does not import TileLang.
"""

from functools import lru_cache

import torch


def _ceil_multiple(value: int, block: int) -> int:
    return ((value + block - 1) // block) * block


@lru_cache(maxsize=128)
def _build_kernel(routes, m, k, n, dtype_name, transpose_a, transpose_b, capability, device_index):
    """Build one specialization without cross-architecture/device cache reuse.

    Called while the desired input CUDA device is current. Boundary handling was
    checked on A100 for a limited set of regular and irregular shapes.
    """
    # Both remain in the cache key although the compiler detects the current
    # CUDA device. Device binding of compiled callables must still be verified.
    del capability, device_index
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError(
            "TileLang is required for this CUDA backend; install a pinned, "
            "CUDA-compatible TileLang version before running it."
        ) from exc

    dtype = T.float16 if dtype_name == "float16" else T.bfloat16
    block_m, block_n, block_k = 16, 64, 32
    m_tiles, n_tiles = _ceil_multiple(m, block_m) // block_m, _ceil_multiple(n, block_n) // block_n
    total_tiles = routes * m_tiles * n_tiles
    k_tiles = _ceil_multiple(k, block_k) // block_k
    a_shape = (routes, k, m) if transpose_a else (routes, m, k)
    b_shape = (routes, n, k) if transpose_b else (routes, k, n)
    a_tile = (block_k, block_m) if transpose_a else (block_m, block_k)
    b_tile = (block_n, block_k) if transpose_b else (block_k, block_n)

    @tilelang.jit(out_idx=[2], target="cuda")
    def make_bmm():
        @T.prim_func
        def main(
            a: T.Tensor(a_shape, dtype),
            b: T.Tensor(b_shape, dtype),
            out: T.Tensor((routes, m, n), dtype),
        ):
            # Flatten the grid to avoid a small device grid-y/z limit. The
            # precise lowering/layout must be checked on the target A100.
            with T.Kernel(total_tiles, threads=128) as block:
                col_tile = block % n_tiles
                row_tile = (block // n_tiles) % m_tiles
                route = block // (n_tiles * m_tiles)
                a_shared = T.alloc_shared(a_tile, dtype)
                b_shared = T.alloc_shared(b_tile, dtype)
                acc = T.alloc_fragment((block_m, block_n), T.float32)
                T.clear(acc)
                for kk in T.Pipelined(k_tiles, num_stages=2):
                    if transpose_a:
                        T.copy(a[route, kk * block_k, row_tile * block_m], a_shared)
                    else:
                        T.copy(a[route, row_tile * block_m, kk * block_k], a_shared)
                    if transpose_b:
                        T.copy(b[route, col_tile * block_n, kk * block_k], b_shared)
                    else:
                        T.copy(b[route, kk * block_k, col_tile * block_n], b_shared)
                    T.gemm(a_shared, b_shared, acc, transpose_A=transpose_a, transpose_B=transpose_b)
                T.copy(acc, out[route, row_tile * block_m, col_tile * block_n])

        return main

    return make_bmm()



def _physical_layout(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return dense physical view and whether its last two dims are reversed.

    Dense transpose is only recognized when swapping the last two dimensions
    yields a contiguous tensor, including valid contiguous storage offsets.
    Arbitrary slices/expands/overlaps retain the original safe copy fallback.
    """
    if x.is_contiguous():
        return x, False
    base = x.transpose(1, 2)
    if base.is_contiguous():
        return base, True
    return x.contiguous(), False


def tilelang_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute forward-only batched GEMM for per-route independent states.

    Args:
        a: CUDA FP16/BF16 [R, M, K], not requiring gradients.
        b: CUDA FP16/BF16 [R, K, N], not requiring gradients.

    Returns:
        Contiguous CUDA tensor [R, M, N] in the input dtype, from FP32
        accumulation. Inputs and outputs must not be used as a replacement for
        PyTorch autograd unless the caller supplies an explicit correct
        backward and higher-order derivative implementation.

    Bounds handling is fused into the kernel; there is no automatic CPU fallback.
    """
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("a and b must be PyTorch tensors")
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("a must be [R,M,K] and b must be [R,K,N]")
    if a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
        raise ValueError("a and b must have matching R and K dimensions")
    if any(int(size) <= 0 for size in (*a.shape, *b.shape)):
        raise ValueError("R, M, K and N must all be positive")
    if a.device != b.device or a.device.type != "cuda":
        raise ValueError("a and b must be on the same CUDA device")
    if torch.version.cuda is None:
        raise RuntimeError("this backend requires a CUDA PyTorch build, not ROCm")
    if a.dtype != b.dtype or a.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("a and b must both be FP16 or both be BF16")
    if a.requires_grad or b.requires_grad:
        raise ValueError(
            "tilelang_bmm is forward-only and has no registered autograd; "
            "use a verified differentiable wrapper instead"
        )

    routes, m, k = (int(dim) for dim in a.shape)
    n = int(b.shape[2])
    m_padded, k_padded, n_padded = (
        _ceil_multiple(m, 16), _ceil_multiple(k, 32), _ceil_multiple(n, 64)
    )
    total_tiles = routes * (m_padded // 16) * (n_padded // 64)
    if total_tiles > 2_147_483_647:
        raise ValueError("flattened CUDA grid exceeds the supported grid-x bound")

    # Device selection matters on heterogeneous/multi-GPU hosts: specialize
    # and launch on the same device as the tensors, not the ambient default.
    with torch.cuda.device(a.device):
        capability = torch.cuda.get_device_capability(a.device)
        device_index = a.device.index if a.device.index is not None else torch.cuda.current_device()
        if capability < (8, 0):
            raise RuntimeError("this candidate targets SM80 or newer; actual support must be tested")
        if a.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is not supported on this CUDA device")
        dtype_name = "float16" if a.dtype == torch.float16 else "bfloat16"
        a_physical, transpose_a = _physical_layout(a)
        b_physical, transpose_b = _physical_layout(b)
        kernel = _build_kernel(routes, m, k, n, dtype_name, transpose_a, transpose_b, capability, device_index)
        return kernel(a_physical, b_physical)
