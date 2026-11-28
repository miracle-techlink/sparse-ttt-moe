"""Target GPU checks for TileLang stage VJPs; never silently fall back.

Skipped without CUDA/TileLang; a pass still needs actual A100 identity in the
benchmark report. These compare ordinary first outer VJPs, not gradgrad.
"""
import importlib.util
import unittest
import torch
import torch.nn.functional as F

from sparse_ttt.backends.tilelang.tanh_grad_kernel import tanh_and_slope
from sparse_ttt.backends.tilelang.pointwise_kernel import gradient_product
from sparse_ttt.backends.tilelang.state_update_kernel import selected_state_update
from sparse_ttt.backends.tilelang.gated_loss_kernel import gated_prediction_loss
from sparse_ttt.backends.tilelang.physical_backprojection_kernel import physical_backprojection


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                     'CUDA and TileLang required; no A100 verification was performed')
class TileLangMetaVjpGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch.cuda.get_device_capability() < (8,0):
            raise unittest.SkipTest('candidate requires SM80 or newer')
        cls.old_tf32=torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32=False

    @classmethod
    def tearDownClass(cls):
        torch.backends.cuda.matmul.allow_tf32=cls.old_tf32

    def setUp(self):
        torch.manual_seed(171)

    def compare(self, ref, candidate, values):
        left=ref(*values); right=candidate(*values)
        if not isinstance(left,tuple): left=(left,)
        if not isinstance(right,tuple): right=(right,)
        self.assertEqual(len(left),len(right))
        weights=[torch.randn_like(x) for x in left]
        for a,b in zip(left,right):
            torch.testing.assert_close(a,b,rtol=2e-4,atol=2e-5)
        ga=torch.autograd.grad(sum((x*w).sum() for x,w in zip(left,weights)),values)
        gb=torch.autograd.grad(sum((x*w).sum() for x,w in zip(right,weights)),values)
        for a,b in zip(ga,gb):
            torch.testing.assert_close(a,b,rtol=3e-4,atol=3e-5)

    def test_tanh_product_state_vjps(self):
        x=torch.randn(3,7,device='cuda',requires_grad=True)
        self.compare(lambda x:(x.tanh(),1-x.tanh().square()),
                     lambda x:tanh_and_slope(x,backend='tilelang'),(x,))
        a=torch.randn(3,7,device='cuda',requires_grad=True)
        b=torch.randn(3,7,device='cuda',requires_grad=True)
        self.compare(lambda a,b:a*b,lambda a,b:gradient_product(a,b,backend='tilelang'),(a,b))
        a,b,c,d=[torch.randn(n,device='cuda',requires_grad=True) for n in (17,17,31,31)]
        lr=torch.tensor(.12,device='cuda',requires_grad=True)
        self.compare(lambda a,b,c,d,l:(a-l*b,c-l*d),
                     lambda a,b,c,d,l:selected_state_update(a,b,c,d,l,backend='tilelang'),(a,b,c,d,lr))

    def test_gated_loss_vjp_mixed_valid(self):
        ex=torch.randn(3,2,5,device='cuda',requires_grad=True)
        gate=torch.randn(3,2,device='cuda',requires_grad=True)
        head=torch.randn(4,5,device='cuda',requires_grad=True)
        bias=torch.randn(4,device='cuda',requires_grad=True)
        target=torch.randn(3,4,device='cuda')
        target[1]=float('nan')
        valid=torch.tensor([True,False,True],device='cuda')
        def ref(ex,gate,head,bias):
            ex=torch.where(valid[:,None,None],ex,torch.zeros_like(ex))
            gate=torch.where(valid[:,None],gate,torch.zeros_like(gate))
            y=F.linear((ex*gate[...,None]).sum(1),head,bias)
            safe=torch.where(valid[:,None],target,torch.zeros_like(target))
            r=torch.where(valid[:,None],y-safe,torch.zeros_like(y))
            return y,.5*r.square().mean(-1)
        self.compare(ref,lambda ex,gate,head,bias:gated_prediction_loss(
            ex,gate,head,bias,target,valid,backend='tilelang'),(ex,gate,head,bias))

    def test_backprojection_vjp_mixed_valid(self):
        pred=torch.randn(3,4,device='cuda',requires_grad=True)
        head=torch.randn(4,5,device='cuda',requires_grad=True)
        gate=torch.randn(3,2,device='cuda',requires_grad=True)
        target=torch.randn(3,4,device='cuda');target[1]=float('nan')
        valid=torch.tensor([True,False,True],device='cuda')
        def ref(pred,head,gate):
            safe=torch.where(valid[:,None],target,torch.zeros_like(target))
            residual=torch.where(valid[:,None],pred-safe,torch.zeros_like(pred))
            g=torch.where(valid[:,None],gate,torch.zeros_like(gate))
            return g[...,None]*((residual/4)@head)[:,None,:]
        self.compare(ref,lambda pred,head,gate:physical_backprojection(
            pred,head,gate,target,valid,backend='tilelang'),(pred,head,gate))

    def test_higher_order_fails_explicitly(self):
        a=torch.randn(3,2,device='cuda',requires_grad=True)
        b=torch.randn(3,2,device='cuda',requires_grad=True)
        c=torch.randn(3,2,device='cuda',requires_grad=True)
        d=torch.randn(3,2,device='cuda',requires_grad=True)
        lr=torch.tensor(.1,device='cuda',requires_grad=True)
        y,_=selected_state_update(a,b,c,d,lr,backend='tilelang')
        (grad,)=torch.autograd.grad(y.sum(),b,create_graph=True)
        with self.assertRaisesRegex(NotImplementedError,'third-order'):
            torch.autograd.grad(grad.sum(),lr,create_graph=True)


if __name__ == '__main__':
    unittest.main()
