import unittest
import importlib.util
import torch
from sparse_ttt.backends.tilelang.route_kernel import route_topk, router_linear


class RouteTests(unittest.TestCase):
    def test_equal_route_and_gate_and_tie_policy(self):
        x=torch.tensor([[1.,4.,4.,-2.],[2.,2.,3.,1.]],dtype=torch.float64,requires_grad=True)
        for k in (1,2,4):
            a,g=route_topk(x,k,backend='eager')
            b,h=route_topk(x,k,backend='emulated')
            self.assertTrue(torch.equal(a,b))
            torch.testing.assert_close(g,h)
        self.assertEqual(route_topk(x,2,backend='emulated')[0].tolist(),[[1,2],[2,0]])

    def test_gradcheck_and_gradgradcheck_away_from_ties(self):
        x=torch.tensor([[0.1,1.2,-0.4,2.3],[0.9,-0.8,2.1,1.3]],dtype=torch.float64,requires_grad=True)
        fn=lambda y:route_topk(y,2,backend='emulated')[1]
        self.assertTrue(torch.autograd.gradcheck(fn,(x,)))
        self.assertTrue(torch.autograd.gradgradcheck(fn,(x,)))

    def test_tilelang_never_silent_cpu_fallback_and_bad_k(self):
        x=torch.ones(2,4)
        with self.assertRaisesRegex(ValueError,'CUDA'):
            route_topk(x,2)
        for k in (0,5,True):
            with self.assertRaises(ValueError):route_topk(x,k,backend='eager')

    def test_projection_vjp_and_double_backward(self):
        torch.manual_seed(22)
        x=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        w=torch.randn(4,3,dtype=torch.float64,requires_grad=True)
        bias=torch.randn(4,dtype=torch.float64,requires_grad=True)
        fn=lambda *xs: router_linear(*xs,backend='emulated')
        torch.testing.assert_close(fn(x,w,bias),router_linear(x,w,bias,backend='eager'))
        self.assertTrue(torch.autograd.gradcheck(fn,(x,w,bias)))
        self.assertTrue(torch.autograd.gradgradcheck(fn,(x,w,bias)))

    def test_projection_rejects_tilelang_cpu(self):
        with self.assertRaisesRegex(ValueError,'CUDA FP32'):
            router_linear(torch.ones(1,3),torch.ones(4,3),torch.ones(4))

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                         'CUDA and TileLang required')
    def test_cuda_projection_and_routing_first_vjp(self):
        torch.manual_seed(8)
        x=torch.randn(2,7,device='cuda',requires_grad=True)
        w=torch.randn(5,7,device='cuda',requires_grad=True)
        bias=torch.tensor([0.,.13,.27,.41,.55],device='cuda',requires_grad=True)
        params=(x,w,bias)
        def calc(backend):
            logits=router_linear(*params,backend=backend)
            idx,gates=route_topk(logits,2,backend=backend)
            return idx,gates,torch.autograd.grad(gates.sum(),params)
        indices,gates,grads=calc('eager')
        actual_i,actual_g,actual_grads=calc('tilelang')
        self.assertTrue(torch.equal(indices,actual_i))
        torch.testing.assert_close(gates,actual_g,rtol=2e-4,atol=2e-4)
        for a,b in zip(grads,actual_grads):
            torch.testing.assert_close(a,b,rtol=5e-4,atol=5e-4)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                         'CUDA and TileLang required')
    def test_cuda_projection_and_routing_second_vjp(self):
        torch.manual_seed(807)
        x=torch.randn(2,7,device='cuda',requires_grad=True)
        w=torch.randn(5,7,device='cuda',requires_grad=True)
        bias=torch.tensor([0.,.13,.27,.41,.55],device='cuda',requires_grad=True)
        params=(x,w,bias)
        probes=[torch.randn_like(p) for p in params]
        def calc(backend):
            logits=router_linear(*params,backend=backend)
            ids,gates=route_topk(logits,2,backend=backend)
            grads=torch.autograd.grad(gates.square().sum(),params,create_graph=True)
            hvp=torch.autograd.grad(sum((g*v).sum() for g,v in zip(grads,probes)),params)
            return ids,hvp
        gold,gh=calc('eager')
        actual,ah=calc('tilelang')
        self.assertTrue(torch.equal(gold,actual))
        for x,y in zip(gh,ah): torch.testing.assert_close(x,y,rtol=2e-3,atol=2e-4)

if __name__=='__main__': unittest.main()
