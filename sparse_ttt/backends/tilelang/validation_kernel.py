"""Safety checks with a device-side status and a strict synchronous wrapper.

The TileLang kernels are correctness-first candidates and have NOT been
compiled or executed on CUDA.  A status tensor is deliberately *not* a
capability to access memory: callers using externally supplied indices must
call ``validate_indices`` and wait for its check before launching state I/O.
Eliminating the final host synchronization requires an explicitly asynchronous
error protocol and guarded consumers; this module does not claim either.
"""
from functools import lru_cache
import torch

INDEX_RANGE = 1
INDEX_DUPLICATE = 2
TRANSITION_STALE = 1
TRANSITION_NONFINITE = 2
TRANSITION_ANY_VALID = 4


def _device_key(tensor):
    if tensor.device.type != 'cuda' or torch.version.cuda is None:
        raise ValueError('TileLang validation requires CUDA; no fallback')
    cap = torch.cuda.get_device_capability(tensor.device)
    if cap < (8, 0):
        raise RuntimeError('validation candidate requires SM80 or newer')
    index = tensor.device.index if tensor.device.index is not None else torch.cuda.current_device()
    return index, cap


@lru_cache(maxsize=128)
def _index_kernel(batch, topk, experts, index_dtype, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA validation') from exc
    dtype = T.int64 if index_dtype == 'int64' else T.int32

    @tilelang.jit(out_idx=[1], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(indices: T.Tensor((batch, topk), dtype), status: T.Tensor((1,), T.int32)):
            with T.Kernel(1, threads=32):
                out_of_range = T.alloc_local((1,), T.int32)
                duplicate = T.alloc_local((1,), T.int32)
                for _ in T.Parallel(1):
                    out_of_range[0] = 0
                    duplicate[0] = 0
                    for b in T.serial(batch):
                        for j in T.serial(topk):
                            value = indices[b, j]
                            if value < 0 or value >= experts:
                                out_of_range[0] = 1
                            for previous in T.serial(topk):
                                if previous < j and value == indices[b, previous]:
                                    duplicate[0] = 1
                    status[0] = out_of_range[0] + 2 * duplicate[0]
        return main
    return make_kernel()


def indices_status(indices, experts, *, backend='tilelang'):
    """Return device int32[1]: bit 0 = range error, bit 1 = duplicate.

    Duplicate and bounds checks include all rows, even inactive sessions.
    `tilelang` checks the original integer width, before any int32 conversion.
    This is only a device status; reading it synchronously is the caller's
    responsibility. Mutating indices while checks/consumers run is forbidden.
    """
    if not isinstance(indices, torch.Tensor) or indices.ndim != 2:
        raise ValueError('indices must be [B,K]')
    batch, topk = indices.shape
    if not isinstance(experts, int) or isinstance(experts, bool) or not 0 < experts < 2**31:
        raise ValueError('experts must be a positive integer fitting int32')
    if min(batch, topk) < 1 or topk > experts:
        raise ValueError('nonempty B/K and K <= experts required')
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError('indices must be int32/int64')
    if backend not in ('eager', 'emulated', 'tilelang'):
        raise ValueError('unknown validation backend')
    if backend == 'emulated' and indices.device.type != 'cpu':
        raise ValueError('emulated validation is CPU-only')
    if backend == 'tilelang':
        index, cap = _device_key(indices)
        with torch.cuda.device(indices.device):
            return _index_kernel(batch, topk, experts, str(indices.dtype).split('.')[-1], index, cap)(indices.contiguous())
    invalid = ((indices < 0) | (indices >= experts)).any()
    if topk > 1:
        eq = indices.unsqueeze(2) == indices.unsqueeze(1)
        # No triangular tensor allocation: zero the diagonal via comparison
        # to a small on-device index vector.
        order = torch.arange(topk, device=indices.device)
        dup = (eq & (order[:, None] < order[None, :])).any()
    else:
        dup = torch.zeros((), device=indices.device, dtype=torch.bool)
    return (invalid.to(torch.int32) + 2 * dup.to(torch.int32)).reshape(1)


def validate_indices(indices, experts, *, backend='tilelang'):
    """Reject invalid indices before memory access, with one status read.

    On CUDA reading the status synchronizes the stream. A host exception with
    the existing API requires this synchronization; no silent async fallback.
    """
    code = int(indices_status(indices, experts, backend=backend).item())
    if code & INDEX_RANGE:
        raise ValueError('expert index out of range')
    if code & INDEX_DUPLICATE:
        raise ValueError('expert indices must be unique within each session')


@lru_cache(maxsize=128)
def _transition_kernel(batch, sensors, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA transition validation') from exc

    @tilelang.jit(out_idx=[5], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(version: T.Tensor((batch,), T.int64), previous: T.Tensor((batch,), T.int64),
                 active: T.Tensor((batch,), T.bool), feedback: T.Tensor((batch,), T.bool),
                 observed: T.Tensor((batch, sensors), T.float32), status: T.Tensor((1,), T.int32)):
            with T.Kernel(1, threads=32):
                stale = T.alloc_local((1,), T.int32)
                invalid = T.alloc_local((1,), T.int32)
                any_valid = T.alloc_local((1,), T.int32)
                for _ in T.Parallel(1):
                    stale[0] = 0
                    invalid[0] = 0
                    any_valid[0] = 0
                    for b in T.serial(batch):
                        if active[b] and feedback[b]:
                            any_valid[0] = 1
                            if version[b] != previous[b]:
                                stale[0] = 1
                            for p in T.serial(sensors):
                                val = observed[b, p]
                                # T.isnan is intentional: x != x may be folded
                                # away by compiler simplification.
                                if T.isnan(val) or val > T.float32(3.4028234663852886e38) or val < T.float32(-3.4028234663852886e38):
                                    invalid[0] = 1
                    status[0] = stale[0] + 2 * invalid[0] + 4 * any_valid[0]
        return main
    return make_kernel()


def transition_status(version, pending_version, active, feedback_valid, outcome, *, backend='tilelang'):
    """Device int32[1]: stale=1, invalid effective outcome=2, any valid=4.

    Checks only effective lanes. Does not validate a global session identity
    or model parameter version. CUDA consumes bool masks directly; contiguous
    materialization may still be needed for non-contiguous inputs.
    """
    if version.ndim != 1 or version.dtype != torch.int64 or version.numel() < 1:
        raise ValueError('version must be nonempty int64[B]')
    batch = version.numel()
    if pending_version.shape != (batch,) or pending_version.dtype != torch.int64 or pending_version.device != version.device:
        raise ValueError('pending_version must match version')
    if any(x.shape != (batch,) or x.dtype != torch.bool or x.device != version.device for x in (active, feedback_valid)):
        raise ValueError('active and feedback_valid must be bool[B] on version device')
    if outcome.ndim != 2 or outcome.shape[0] != batch or outcome.shape[1] < 1 or outcome.device != version.device or not outcome.is_floating_point():
        raise ValueError('outcome must be floating [B,P] on version device')
    if backend not in ('eager', 'emulated', 'tilelang'):
        raise ValueError('unknown validation backend')
    if backend == 'emulated' and version.device.type != 'cpu':
        raise ValueError('emulated validation is CPU-only')
    if backend == 'tilelang':
        if outcome.dtype != torch.float32:
            raise ValueError('TileLang transition validation requires FP32 outcome')
        index, cap = _device_key(version)
        with torch.cuda.device(version.device):
            return _transition_kernel(batch, outcome.shape[1], index, cap)(
                version.contiguous(), pending_version.contiguous(), active.contiguous(),
                feedback_valid.contiguous(), outcome.contiguous())
    effective = active & feedback_valid
    stale = ((version != pending_version) & effective).any()
    invalid = ((~torch.isfinite(outcome)) & effective[:, None]).any()
    return (stale.to(torch.int32) + 2 * invalid.to(torch.int32) + 4 * effective.any().to(torch.int32)).reshape(1)


def validate_transition(version, pending_version, active, feedback_valid, outcome, *, backend='tilelang'):
    """Strict transition check; synchronize once and return any-valid bool."""
    code = int(transition_status(version, pending_version, active, feedback_valid, outcome, backend=backend).item())
    if code & TRANSITION_STALE:
        raise ValueError('stale transition: state advanced or reset after action')
    if code & TRANSITION_NONFINITE:
        raise ValueError('valid observed_outcome must be finite')
    return bool(code & TRANSITION_ANY_VALID)


@lru_cache(maxsize=128)
def _finite_sessions_kernel(batch, d1, d2, d3, input_count, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as exc:
        raise RuntimeError('TileLang is required for CUDA finite validation') from exc

    @tilelang.jit(out_idx=[4], target='cuda')
    def make_kernel():
        @T.prim_func
        def main(active: T.Tensor((batch,), T.bool),
                 value1: T.Tensor((batch, d1), T.float32),
                 value2: T.Tensor((batch, d2), T.float32),
                 value3: T.Tensor((batch, d3), T.float32),
                 status: T.Tensor((1,), T.int32)):
            with T.Kernel(1, threads=32):
                invalid = T.alloc_local((1,), T.int32)
                for _ in T.Parallel(1):
                    invalid[0] = 0
                    for b in T.serial(batch):
                        if active[b]:
                            for d in T.serial(d1):
                                x = value1[b, d]
                                if T.isnan(x) or x > T.float32(3.4028234663852886e38) or x < T.float32(-3.4028234663852886e38):
                                    invalid[0] = 1
                            for d in T.serial(d2):
                                x = value2[b, d]
                                if T.isnan(x) or x > T.float32(3.4028234663852886e38) or x < T.float32(-3.4028234663852886e38):
                                    invalid[0] = 1
                            # With two inputs the third pointer aliases value2
                            # and this static branch is skipped entirely.
                            if input_count == 3:
                                for d in T.serial(d3):
                                    x = value3[b, d]
                                    if T.isnan(x) or x > T.float32(3.4028234663852886e38) or x < T.float32(-3.4028234663852886e38):
                                        invalid[0] = 1
                    status[0] = invalid[0]
        return main
    return make_kernel()


def finite_sessions_status(active, *values, backend='tilelang'):
    """Return device int32[1] indicating a nonfinite value in active lanes.

    ``active`` is bool[B]; ``values`` contains exactly two or three floating
    tensors [B,D_i] on the same device. CUDA candidate currently accepts FP32
    only and uses T.isnan deliberately to avoid NaN-unsafe compiler folding.
    Returning a status does not throw on invalid data; consumers must not use
    an unchecked status as proof of validity.
    """
    if not isinstance(active, torch.Tensor) or active.ndim != 1 or active.dtype != torch.bool or active.numel() < 1:
        raise ValueError('active must be nonempty bool[B]')
    if len(values) not in (2, 3):
        raise ValueError('expected two or three tensors [B,D]')
    batch = active.numel()
    if any(not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] != batch or
           x.shape[1] < 1 or x.device != active.device or not x.is_floating_point() for x in values):
        raise ValueError('values must be nonempty floating [B,D] on active device')
    if backend not in ('eager', 'emulated', 'tilelang'):
        raise ValueError('unknown validation backend')
    if backend == 'emulated' and active.device.type != 'cpu':
        raise ValueError('emulated validation is CPU-only')
    if backend == 'tilelang':
        if any(x.dtype != torch.float32 for x in values):
            raise ValueError('TileLang finite validation requires FP32 values')
        index, cap = _device_key(active)
        # Avoid a temporary allocation for absent third input. The corresponding
        # branch is static false and is not consulted for 2-input checks.
        third = values[2] if len(values) == 3 else values[1]
        with torch.cuda.device(active.device):
            return _finite_sessions_kernel(batch, values[0].shape[1], values[1].shape[1],
                                           third.shape[1], len(values), index, cap)(
                active.contiguous(), values[0].contiguous(), values[1].contiguous(), third.contiguous())
    # Each check stays on-device; validate_finite_sessions performs one read.
    invalid = torch.zeros((), dtype=torch.bool, device=active.device)
    for value in values:
        invalid = invalid | ((~torch.isfinite(value)) & active[:, None]).any()
    return invalid.to(torch.int32).reshape(1)


def validate_finite_sessions(active, *values, backend='tilelang', message='active inputs must be finite'):
    """Synchronously reject active-lane NaN or +/-Inf, ignoring inactive lanes.

    This performs one CUDA status read; avoiding it while preserving immediate
    Python exceptions is not possible with this interface. Values must not be
    mutated concurrently between validation and their eventual consumption.
    """
    code = int(finite_sessions_status(active, *values, backend=backend).item())
    if code:
        raise ValueError(message)
