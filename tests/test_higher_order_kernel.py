"""Tests of tanh VJP calculus; GPU test requires CUDA and TileLang."""
import importlib.util
import unittest
import torch
from sparse_ttt.backends.tilelang.higher_order_kernel import TanhVjp, StateVjp
from sparse_ttt.backends.tilelang.tanh_grad_kernel import tanh_and_slope
from sparse_ttt.backends.tilelang.pointwise_kernel import gradient_product
from sparse_ttt.backends.tilelang.state_update_kernel import selected_state_update
from sparse_ttt.backends.tilelang.gated_second_kernel import GatedVjp
from sparse_ttt.backends.tilelang.gated_loss_kernel import gated_prediction_loss


class EmulatedTanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        h=x.tanh(); s=1-h.square(); ctx.save_for_backward(h,s); return h,s
    @staticmethod
    def backward(ctx,dh,ds):
        h,s=ctx.saved_tensors
        if dh is None: dh=torch.zeros_like(h)
        if ds is None: ds=torch.zeros_like(s)
        return TanhVjp.apply(h,s,dh,ds,'emulated')


class HigherOrderCpuTests(unittest.TestCase):
    def test_invalid_nan_loss_cotangent_does_not_pollute_gated_vjp(self):
        torch.manual_seed(83)
        ex=torch.randn(2,2,3,dtype=torch.double,requires_grad=True)
        gate=torch.randn(2,2,dtype=torch.double,requires_grad=True)
        head=torch.randn(4,3,dtype=torch.double,requires_grad=True)
        bias=torch.randn(4,dtype=torch.double,requires_grad=True)
        dp=torch.randn(2,4,dtype=torch.double,requires_grad=True)
        dl=torch.randn(2,dtype=torch.double);dl[1]=float('nan');dl.requires_grad_()
        target=torch.randn(2,4,dtype=torch.double);target[1]=float('nan')
        valid=torch.tensor([True,False])
        values=(ex,gate,head,bias,dp,dl)
        out=GatedVjp.apply(ex,gate,head,bias,target,valid,dp,dl,'emulated')
        self.assertTrue(all(torch.isfinite(x).all() for x in out))
        grads=torch.autograd.grad(sum(x.square().sum() for x in out),values)
        self.assertTrue(all(torch.isfinite(x).all() for x in grads))
        self.assertEqual(grads[-1][1].item(),0.)

    def test_tanh_vjp_and_complete_activation_gradgrad(self):
        torch.manual_seed(72)
        values=tuple(torch.randn(2,3,dtype=torch.double,requires_grad=True) for _ in range(4))
        fun=lambda h,s,dh,ds:TanhVjp.apply(h,s,dh,ds,'emulated')
        self.assertTrue(torch.autograd.gradcheck(fun,values))
        self.assertTrue(torch.autograd.gradgradcheck(fun,values))
        x=torch.randn(2,3,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(EmulatedTanh.apply,(x,)))
        self.assertTrue(torch.autograd.gradgradcheck(EmulatedTanh.apply,(x,)))

    def test_state_first_vjp_gradcheck_and_gradgradcheck(self):
        torch.manual_seed(75)
        d1,g1,d2,g2=[torch.randn(n,dtype=torch.double,requires_grad=True) for n in (5,5,7,7)]
        lr=torch.tensor(.13,dtype=torch.double,requires_grad=True)
        f=lambda a,b,c,d,l:StateVjp.apply(a,b,c,d,l,'emulated',True)
        self.assertTrue(torch.autograd.gradcheck(f,(d1,g1,d2,g2,lr)))
        self.assertTrue(torch.autograd.gradgradcheck(f,(d1,g1,d2,g2,lr)))

    def test_gated_loss_vjp_gradcheck_and_gradgradcheck(self):
        torch.manual_seed(76)
        shapes=((2,2,3),(2,2),(4,3),(4,),(2,4),(2,))
        ex,gate,head,bias,dp,dl=[torch.randn(*s,dtype=torch.double,requires_grad=True) for s in shapes]
        target=torch.randn(2,4,dtype=torch.double);target[1]=float('nan')
        valid=torch.tensor([True,False])
        f=lambda e,g,h,b,p,l:GatedVjp.apply(e,g,h,b,target,valid,p,l,'emulated')
        self.assertTrue(torch.autograd.gradcheck(f,(ex,gate,head,bias,dp,dl)))
        self.assertTrue(torch.autograd.gradgradcheck(f,(ex,gate,head,bias,dp,dl)))


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'), 'CUDA/TileLang required')
class HigherOrderCudaTests(unittest.TestCase):
    def test_tanh_and_product_hvp(self):
        torch.manual_seed(73)
        x=torch.randn(3,7,device='cuda',requires_grad=True)
        v=torch.randn_like(x)
        def check(fn):
            y=fn(x)
            first,=torch.autograd.grad(y,x,create_graph=True)
            return torch.autograd.grad((first*v).sum(),x)[0]
        gold=check(lambda z:(z.tanh()+0.2*(1-z.tanh().square())).square().sum())
        actual=check(lambda z:(lambda hs:(hs[0]+0.2*hs[1]).square().sum())(tanh_and_slope(z)))
        torch.testing.assert_close(gold,actual,rtol=1e-3,atol=1e-4)
        gold=check(lambda z:(z*z).square().sum())
        actual=check(lambda z:gradient_product(z,z).square().sum())
        torch.testing.assert_close(gold,actual,rtol=1e-3,atol=1e-4)

    def test_state_two_weights_learnable_lr_hvp(self):
        torch.manual_seed(74)
        a,b,c,d=[torch.randn(n,device='cuda',requires_grad=True) for n in (5,5,7,7)]
        lr=torch.tensor(.12,device='cuda',requires_grad=True)
        vals=(a,b,c,d,lr)
        probe=[torch.randn_like(v) for v in vals]
        def hvp(op):
            y1,y2=op(*vals)
            grad=torch.autograd.grad(y1.square().sum()+y2.square().sum(),vals,create_graph=True)
            return torch.autograd.grad(sum((g*p).sum() for g,p in zip(grad,probe)),vals)
        gold=hvp(lambda a,b,c,d,l:(a-l*b,c-l*d))
        actual=hvp(lambda a,b,c,d,l:selected_state_update(a,b,c,d,l))
        for x,y in zip(gold,actual): torch.testing.assert_close(x,y,rtol=1e-3,atol=1e-4)

    def test_gated_loss_hvp_mixed_valid(self):
        torch.manual_seed(77)
        vals=tuple(torch.randn(*s,device='cuda',requires_grad=True) for s in ((2,2,3),(2,2),(4,3),(4,)))
        target=torch.randn(2,4,device='cuda');target[1]=float('nan')
        valid=torch.tensor([True,False],device='cuda')
        probes=[torch.randn_like(v) for v in vals]
        def hvp(backend):
            pred,loss=gated_prediction_loss(*vals,target,valid,backend=backend)
            gradients=torch.autograd.grad(pred.square().sum()+loss.sum(),vals,create_graph=True)
            return torch.autograd.grad(sum((g*p).sum() for g,p in zip(gradients,probes)),vals)
        gold=hvp('eager');actual=hvp('tilelang')
        for x,y in zip(gold,actual): torch.testing.assert_close(x,y,rtol=1e-3,atol=1e-4)
