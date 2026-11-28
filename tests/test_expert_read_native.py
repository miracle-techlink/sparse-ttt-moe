import importlib.util
import unittest
import torch
from sparse_ttt.backends.tilelang.expert_read_kernel import expert_read_native, merge_experts


class NativeReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_merge_gradcheck_and_gradgradcheck(self):
        torch.manual_seed(48)
        y=torch.randn(2,3,4,dtype=torch.float64,requires_grad=True)
        g=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        f=lambda a,b:merge_experts(a,b,backend='emulated')
        self.assertTrue(torch.autograd.gradcheck(f,(y,g)))
        self.assertTrue(torch.autograd.gradgradcheck(f,(y,g)))

    def test_read_values_and_vjps_match_eager(self):
        for dtype,compute in ((torch.float64,None),(torch.float32,torch.bfloat16)):
            torch.manual_seed(49)
            q=torch.randn(2,4,dtype=dtype,requires_grad=True)
            w1=torch.randn(2,2,4,5,dtype=dtype,requires_grad=True)
            w2=torch.randn(2,2,5,4,dtype=dtype,requires_grad=True)
            gates=torch.randn(2,2,dtype=dtype,requires_grad=True)
            args=(q,w1,w2,gates)
            expected=expert_read_native(*args,backend='eager',compute_dtype=compute)
            actual=expert_read_native(*args,backend='emulated',compute_dtype=compute)
            torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            ga=torch.autograd.grad(actual.square().sum(),args,retain_graph=True)
            ge=torch.autograd.grad(expected.square().sum(),args)
            for a,b in zip(ga,ge): torch.testing.assert_close(a,b,atol=0,rtol=0)

    def test_no_cpu_fallback(self):
        q=torch.ones(1,3); a=torch.ones(1,1,3,4); b=torch.ones(1,1,4,3); g=torch.ones(1,1)
        with self.assertRaisesRegex(ValueError,'CUDA'):
            expert_read_native(q,a,b,g,compute_dtype=torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                         'CUDA and TileLang required')
    def test_cuda_mixed_read_and_vjp(self):
        torch.manual_seed(50)
        q=torch.randn(2,7,device='cuda',requires_grad=True)
        a=torch.randn(2,2,7,9,device='cuda',requires_grad=True)
        b=torch.randn(2,2,9,7,device='cuda',requires_grad=True)
        g=torch.randn(2,2,device='cuda',requires_grad=True)
        args=(q,a,b,g)
        def calc(backend):
            out=expert_read_native(*args,backend=backend,compute_dtype=torch.bfloat16)
            return out,torch.autograd.grad(out.square().sum(),args)
        expected,ge=calc('eager'); actual,ga=calc('tilelang')
        torch.testing.assert_close(actual,expected,atol=.05,rtol=.1)
        for x,y in zip(ga,ge): torch.testing.assert_close(x,y,atol=.05,rtol=.1)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                         'CUDA and TileLang required')
    def test_cuda_merge_second_vjp(self):
        torch.manual_seed(51)
        y=torch.randn(2,3,7,device='cuda',requires_grad=True)
        gate=torch.randn(2,3,device='cuda',requires_grad=True)
        params=(y,gate)
        probes=[torch.randn_like(p) for p in params]
        def calc(backend):
            out=merge_experts(y,gate,backend=backend)
            first=torch.autograd.grad(out.square().sum(),params,create_graph=True)
            return torch.autograd.grad(sum((g*v).sum() for g,v in zip(first,probes)),params)
        left,right=calc('eager'),calc('tilelang')
        for x,z in zip(left,right): torch.testing.assert_close(x,z,atol=2e-4,rtol=2e-3)

if __name__=='__main__': unittest.main()
