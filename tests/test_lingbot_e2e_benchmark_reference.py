"""CPU-only checks for the benchmark's differentiable MoE reference.

These are synthetic unit tests; they neither import LingBot nor compare with
its CUDA fused kernel.  The latter comparison is reported separately.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F


SCRIPT = Path(__file__).resolve().parents[1] / 'benchmarks' / 'benchmark_lingbot_e2e_reference.py'
SPEC = importlib.util.spec_from_file_location('lingbot_e2e_benchmark_for_test', SCRIPT)
BENCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCH)


def fixture(dtype, seed=71):
    gen = torch.Generator(device='cpu').manual_seed(seed)
    n, experts, width, hidden, topk = 8, 8, 6, 9, 4
    sample = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64).to(dtype)
    class FakeExperts:
        pass
    fake = SimpleNamespace(Qwen2FusedExperts=FakeExperts, robby_moe_forward=object())
    FakeExperts.forward = lambda *args, **kwargs: None
    BENCH.use_eager_fused_reference(fake)
    block = FakeExperts()
    block.gate_proj = sample(experts, hidden, width)
    block.up_proj = sample(experts, hidden, width)
    block.down_proj = sample(experts, width, hidden)
    x = sample(n, width)
    gates = torch.rand((n, topk), generator=gen, dtype=torch.float64).to(dtype)
    indices = torch.topk(sample(n, experts), topk, dim=-1).indices
    return block, x, gates, indices


def reference_slots(block, x, gates, indices, *, gate_before_down=True, sum_fp32=True):
    """Independent per-route formulation, preserving each token's slot order."""
    n, topk = indices.shape
    per_token = []
    for t in range(n):
        values = []
        for slot in range(topk):
            expert = int(indices[t, slot])
            vec = x[t:t+1]
            hidden = F.silu(F.linear(vec, block.gate_proj[expert])) * F.linear(vec, block.up_proj[expert])
            if gate_before_down:
                val = F.linear(hidden * gates[t, slot], block.down_proj[expert])
            else:
                val = F.linear(hidden, block.down_proj[expert]) * gates[t, slot]
            values.append(val.squeeze(0))
        if sum_fp32:
            out = torch.stack(values).float().sum(dim=0).to(x.dtype)
        else:
            out = torch.zeros_like(values[0])
            for val in values:
                out = out + val
        per_token.append(out)
    return torch.stack(per_token)


def run(block, x, gates, indices):
    return block.forward(module=None, num_experts=block.gate_proj.shape[0],
                         routing_weights=gates, selected_experts=indices,
                         hidden_states=x)


class EagerFusedReferenceTests(unittest.TestCase):
    def test_bf16_gate_before_down_and_fp32_route_reduction(self):
        block, x, gates, indices = fixture(torch.bfloat16)
        actual = run(block, x, gates, indices)
        expected = reference_slots(block, x, gates, indices)
        wrong_gate = reference_slots(block, x, gates, indices, gate_before_down=False)
        wrong_sum = reference_slots(block, x, gates, indices, sum_fp32=False)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertGreater((actual.float() - wrong_gate.float()).abs().max().item(), 0)
        self.assertGreater((actual.float() - wrong_sum.float()).abs().max().item(), 0)

    def test_double_backward_matches_independent_route_reference(self):
        block, x, gates, indices = fixture(torch.float64, seed=19)
        gen = torch.Generator(device='cpu').manual_seed(29)
        dx = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        dg = torch.randn(gates.shape, generator=gen, dtype=gates.dtype)
        upstream = torch.randn(x.shape, generator=gen, dtype=x.dtype)
        def hessian_vector(xval, gval, implementation):
            xv = xval.detach().requires_grad_()
            gv = gval.detach().requires_grad_()
            loss = (implementation(block, xv, gv, indices).sin() * upstream).sum()
            first = torch.autograd.grad(loss, (xv, gv), create_graph=True)
            dot = (first[0] * dx).sum() + (first[1] * dg).sum()
            return torch.autograd.grad(dot, (xv, gv))
        # FP32 casts mean finite differences of the rounded forward are not a
        # valid oracle for PyTorch's straight-through cast-gradient semantics.
        actual = hessian_vector(x, gates, run)
        reference = hessian_vector(x, gates, reference_slots)
        for analytic, expected in zip(actual, reference):
            self.assertGreater(analytic.norm().item(), 0)
            # FP32 expert-vs-slot summation can round differently before the
            # nonlinear outer objective even when both paths are equivalent.
            torch.testing.assert_close(analytic, expected, rtol=1e-4, atol=2e-4)


if __name__ == '__main__':
    unittest.main()
