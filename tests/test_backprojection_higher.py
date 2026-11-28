"""Backprojection higher VJP math on CPU, plus unexecuted CUDA candidate."""
import importlib.util
import unittest
import torch
from sparse_ttt.backends.tilelang.backprojection_second import BackprojectionVjp
from sparse_ttt.backends.tilelang.physical_backprojection_kernel import physical_backprojection


class BackprojectionHigherTests(unittest.TestCase):
    def test_first_vjp_and_second_vjp_with_invalid_target(self):
        torch.manual_seed(961)
        pred=torch.randn(2,3,dtype=torch.double,requires_grad=True)
        head=torch.randn(3,4,dtype=torch.double,requires_grad=True)
        gate=torch.randn(2,2,dtype=torch.double,requires_grad=True)
        up=torch.randn(2,2,4,dtype=torch.double,requires_grad=True)
        target=torch.randn(2,3,dtype=torch.double); target[1]=float('nan')
        valid=torch.tensor([True,False])
        fn=lambda p,h,g,u:BackprojectionVjp.apply(p,h,g,target,valid,u,'emulated')
        inputs=(pred,head,gate,up)
        self.assertTrue(torch.autograd.gradcheck(fn,inputs))
        self.assertTrue(torch.autograd.gradgradcheck(fn,inputs))
        grad=torch.autograd.grad(sum(x.square().sum() for x in fn(*inputs)),inputs)
        self.assertTrue(all(torch.isfinite(x).all() for x in grad))
        self.assertEqual(grad[0][1].abs().max().item(),0.)
        self.assertEqual(grad[2][1].abs().max().item(),0.)

    def test_nan_upstream_in_invalid_lane_cannot_pollute_shared_head(self):
        torch.manual_seed(963)
        pred=torch.randn(2,3,dtype=torch.double,requires_grad=True)
        head=torch.randn(3,4,dtype=torch.double,requires_grad=True)
        gate=torch.randn(2,2,dtype=torch.double,requires_grad=True)
        up=torch.randn(2,2,4,dtype=torch.double)
        up[1]=float('nan')
        up.requires_grad_()
        target=torch.randn(2,3,dtype=torch.double); target[1]=float('nan')
        valid=torch.tensor([True,False])
        outputs=BackprojectionVjp.apply(pred,head,gate,target,valid,up,'emulated')
        self.assertTrue(all(torch.isfinite(x).all() for x in outputs))
        grads=torch.autograd.grad(sum(x.square().sum() for x in outputs),(pred,head,gate,up))
        self.assertTrue(all(torch.isfinite(x).all() for x in grads))
        self.assertEqual(grads[-1][1].abs().max().item(),0.)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                         'CUDA and TileLang required')
    def test_cuda_backprojection_hvp(self):
        torch.manual_seed(962)
        pred=torch.randn(2,3,device='cuda',requires_grad=True)
        head=torch.randn(3,4,device='cuda',requires_grad=True)
        gate=torch.randn(2,2,device='cuda',requires_grad=True)
        target=torch.randn(2,3,device='cuda');target[1]=float('nan')
        valid=torch.tensor([True,False],device='cuda')
        params=(pred,head,gate)
        probes=[torch.randn_like(v) for v in params]
        def calc(backend):
            out=physical_backprojection(pred,head,gate,target,valid,backend=backend)
            first=torch.autograd.grad(out.square().sum(),params,create_graph=True)
            return torch.autograd.grad(sum((x*v).sum() for x,v in zip(first,probes)),params)
        expected,actual=calc('eager'),calc('tilelang')
        for a,b in zip(expected,actual): torch.testing.assert_close(a,b,atol=3e-4,rtol=3e-3)


if __name__=='__main__': unittest.main()
