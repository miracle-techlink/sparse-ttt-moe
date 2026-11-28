"""Exercise the actual custom backward formulas with mocked CPU forwards.

These checks do not compile or execute TileLang or validate CUDA precision.
"""
import unittest
import torch
import torch.nn.functional as F

from sparse_ttt.backends.tilelang.gated_loss_kernel import _GatedLoss, gated_prediction_loss
from sparse_ttt.backends.tilelang.tanh_grad_kernel import _TanhSlope
from sparse_ttt.backends.tilelang.pointwise_kernel import _Product
from sparse_ttt.backends.tilelang.state_update_kernel import _StateUpdate


class CpuGatedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, expert, gates, head, bias, target, valid):
        ctx.save_for_backward(expert, gates, head, bias, target.detach(), valid)
        prediction = F.linear((expert * gates[..., None]).sum(1), head, bias)
        safe_target = torch.where(valid[:, None], target.detach(), prediction.detach())
        return prediction, .5 * (prediction - safe_target).square().mean(-1)
    backward = _GatedLoss.backward


class CpuTanhSlope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        h = torch.tanh(x)
        slope = 1 - h.square()
        ctx.save_for_backward(h, slope)
        return h, slope
    backward = _TanhSlope.backward


class CpuProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return a * b
    backward = _Product.backward


class CpuUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w1, g1, w2, g2, lr):
        ctx.save_for_backward(g1, g2, lr)
        return w1-lr*g1, w2-lr*g2
    backward = _StateUpdate.backward


class KernelVjpCpuTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(190)
        torch.set_num_threads(1)

    def test_gated_vjp_and_second_order_with_invalid_nan_target(self):
        expert = torch.randn(2,2,3,dtype=torch.double,requires_grad=True)
        gate = torch.randn(2,2,dtype=torch.double,requires_grad=True)
        head = torch.randn(4,3,dtype=torch.double,requires_grad=True)
        bias = torch.randn(4,dtype=torch.double,requires_grad=True)
        target = torch.randn(2,4,dtype=torch.double)
        target[1] = float('nan')
        valid = torch.tensor([True, False])
        inputs = (expert, gate, head, bias)
        function = lambda *xs: CpuGatedLoss.apply(*xs, target, valid)
        self.assertTrue(torch.autograd.gradcheck(function, inputs))
        self.assertTrue(torch.autograd.gradgradcheck(function, inputs))
        # Both output VJPs and the masked lane are exercised, not only loss.
        pred, loss = function(*inputs)
        self.assertEqual(loss[1].item(), 0.)
        grads = torch.autograd.grad(pred.sum()+loss.sum(), inputs)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_invalid_feedback_loss_is_zero_to_second_order(self):
        # Regression: pred - pred.detach() is zero numerically but carries
        # a nonzero derivative and creates a spurious invalid-lane Hessian.
        expert = torch.randn(1,2,3,dtype=torch.double,requires_grad=True)
        gate = torch.randn(1,2,dtype=torch.double,requires_grad=True)
        head = torch.randn(4,3,dtype=torch.double,requires_grad=True)
        bias = torch.randn(4,dtype=torch.double,requires_grad=True)
        valid = torch.tensor([False])
        target = torch.full((1,4),float('nan'),dtype=torch.double)
        for backend in ('eager', 'emulated'):
            _, loss = gated_prediction_loss(expert, gate, head, bias, target, valid, backend=backend)
            params = (expert, gate, head, bias)
            grads = torch.autograd.grad(loss.sum(),params,create_graph=True)
            self.assertTrue(all(torch.count_nonzero(g).item() == 0 for g in grads))
            hessian = torch.autograd.grad(sum(g.sum() for g in grads), params)
            self.assertTrue(all(torch.isfinite(g).all() and torch.count_nonzero(g).item() == 0 for g in hessian))

    def test_tanh_slope_vjp_and_double_backward(self):
        x = torch.randn(2,3,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(CpuTanhSlope.apply, (x,)))
        self.assertTrue(torch.autograd.gradgradcheck(CpuTanhSlope.apply, (x,)))

    def test_product_vjp_and_double_backward(self):
        a = torch.randn(3,4,dtype=torch.double,requires_grad=True)
        b = torch.randn(3,4,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(CpuProduct.apply, (a,b)))
        self.assertTrue(torch.autograd.gradgradcheck(CpuProduct.apply, (a,b)))

    def test_update_vjp_and_double_backward(self):
        a = torch.randn(2,3,dtype=torch.double,requires_grad=True)
        b = torch.randn(2,3,dtype=torch.double,requires_grad=True)
        c = torch.randn(2,4,dtype=torch.double,requires_grad=True)
        d = torch.randn(2,4,dtype=torch.double,requires_grad=True)
        lr = torch.tensor(.2,dtype=torch.double,requires_grad=True)
        values = (a,b,c,d,lr)
        self.assertTrue(torch.autograd.gradcheck(CpuUpdate.apply, values))
        self.assertTrue(torch.autograd.gradgradcheck(CpuUpdate.apply, values))


if __name__ == '__main__':
    unittest.main()
