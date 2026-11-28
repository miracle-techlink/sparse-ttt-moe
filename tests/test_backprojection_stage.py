"""CPU checks of the backprojection VJP; NOT a TileLang/GPU kernel test."""
import unittest
from unittest import mock

import torch

from sparse_ttt.backends.tilelang.physical_backprojection_kernel import (
    _Backprojection, physical_backprojection,
)


class BackprojectionStageTests(unittest.TestCase):
    def test_mocked_kernel_vjp_and_higher_vjp_noncontiguous_invalid_nan(self):
        torch.manual_seed(41)
        # Transposes exercise noncontiguous inputs. The invalid row carries NaN
        # values in both target and gate and must not poison the valid row.
        pred = torch.randn(3, 2, dtype=torch.float64).T.requires_grad_()
        head = torch.randn(4, 3, dtype=torch.float64).T.requires_grad_()
        gates = torch.randn(2, 2, dtype=torch.float64).T.requires_grad_()
        target = torch.randn(2, 3, dtype=torch.float64)
        target[1] = float('nan')
        with torch.no_grad():
            gates[1] = float('nan')
        valid = torch.tensor([True, False])
        self.assertFalse(pred.is_contiguous())
        self.assertFalse(head.is_contiguous())
        self.assertFalse(gates.is_contiguous())

        def cpu_mock_forward(ctx, p, h, g, t, v):
            ctx.save_for_backward(p, h, g, t, v)
            return physical_backprojection(p, h, g, t, v, backend='emulated')

        with mock.patch.object(_Backprojection, 'forward', staticmethod(cpu_mock_forward)):
            fn = lambda p, h, g: _Backprojection.apply(p, h, g, target, valid)
            # gradcheck perturbs every gate, including NaN invalid gates, and
            # is ill-defined there; use finite gates to check numerical VJPs.
            finite_gates = torch.where(valid[:, None], gates, torch.zeros_like(gates)).detach().requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(fn, (pred, head, finite_gates)))
            self.assertTrue(torch.autograd.gradgradcheck(fn, (pred, head, finite_gates)))
            out = fn(pred, head, gates)
            grads = torch.autograd.grad(out.sum(), (pred, head, gates), create_graph=True)
            self.assertTrue(torch.isfinite(out).all().item())
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))
            self.assertEqual(out[1].count_nonzero().item(), 0)
            self.assertEqual(grads[0][1].count_nonzero().item(), 0)
            self.assertEqual(grads[2][1].count_nonzero().item(), 0)


if __name__ == '__main__':
    unittest.main()
