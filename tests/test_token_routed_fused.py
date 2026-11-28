"""Numerical coverage for the optional two-kernel inference-only candidate."""
import importlib.util
import subprocess
import sys
import unittest
import torch
from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
from sparse_ttt.backends.tilelang.token_routed_read_fused import token_routed_read_fused

HAS_GPU=torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None

class ValidationTests(unittest.TestCase):
    def test_rejects_cpu_or_bad_shapes(self):
        q=torch.zeros(1,2,3);idx=torch.zeros(1,2,1,dtype=torch.int64)
        gates=torch.ones(1,2,1);w1=torch.zeros(1,4,3,5);w2=torch.zeros(1,4,5,3)
        with self.assertRaisesRegex(ValueError,'CUDA'):token_routed_read_fused(q,idx,gates,w1,w2)
        with self.assertRaisesRegex(ValueError,'rank or shape'):token_routed_read_fused(q,idx,gates[:,:,:0],w1,w2)

@unittest.skipUnless(HAS_GPU,'requires CUDA and TileLang')
class GpuTests(unittest.TestCase):
    def check(self,B,T,E,K,D,H,idx_dtype,gate_dtype):
        torch.manual_seed(187)
        q=(torch.randn(B,T,D,device='cuda')*.2).to(torch.bfloat16)
        idx=torch.randint(E,(B,T,K),device='cuda',dtype=idx_dtype)
        gate=torch.rand(B,T,K,device='cuda').to(gate_dtype)
        w1=torch.randn(B,E,D,H,device='cuda')*.05
        w2=torch.randn(B,E,H,D,device='cuda')*.05
        with torch.no_grad():
            out=token_routed_read_fused(q,idx,gate,w1,w2,trusted_route=True)
            ref=token_routed_read(q,idx,gate,w1,w2,trusted_route=True)
        torch.testing.assert_close(out,ref,atol=.005,rtol=.03)
        return q,idx,gate,w1,w2,out

    def test_odd_dimensions_and_multiple_sessions(self):
        self.check(2,5,4,2,7,11,torch.int64,torch.float32)
        self.check(1,4,5,3,13,17,torch.int32,torch.bfloat16)

    def test_target_real_shape(self):
        self.check(1,51,32,4,128,256,torch.int64,torch.bfloat16)

    def test_unselected_nan_and_session_isolation(self):
        q,idx,g,w1,w2,_=self.check(2,4,4,2,5,9,torch.int64,torch.float32)
        idx[:]=torch.tensor([0,1],device='cuda')
        w1[:,2:]=float('nan');w2[:,2:]=float('nan')
        with torch.no_grad():
            a=token_routed_read_fused(q,idx,g,w1,w2,trusted_route=True)
            w1[0,0].add_(1.)
            b=token_routed_read_fused(q,idx,g,w1,w2,trusted_route=True)
        self.assertTrue(torch.isfinite(a).all());torch.testing.assert_close(a[1],b[1],atol=0,rtol=0)
        self.assertGreater((a[0]-b[0]).abs().max().item(),0.)

    def test_noncontiguous_inputs_and_duplicate_routes(self):
        torch.manual_seed(289)
        q=torch.randn(1,7,3,device='cuda',dtype=torch.bfloat16).transpose(1,2)
        ids=torch.randint(4,(1,2,3),device='cuda',dtype=torch.int64).transpose(1,2)
        ids[:,:,1]=ids[:,:,0]  # repeated experts are legal for a read
        gates=torch.rand(1,2,3,device='cuda').transpose(1,2)
        w1=torch.randn(1,4,7,11,device='cuda')*.05
        w2=torch.randn(1,4,11,7,device='cuda')*.05
        self.assertFalse(q.is_contiguous()); self.assertFalse(ids.is_contiguous())
        with torch.no_grad():
            actual=token_routed_read_fused(q,ids,gates,w1,w2,trusted_route=True)
            expected=token_routed_read(q,ids,gates,w1,w2,trusted_route=True)
        torch.testing.assert_close(actual,expected,atol=.005,rtol=.03)

    def test_invalid_route_raises_in_isolated_cuda_context(self):
        # Device-side assertions poison a CUDA context, so never trigger this
        # case in the parent running the other GPU tests.
        code = """
import torch
from sparse_ttt.backends.tilelang.token_routed_read_fused import token_routed_read_fused
q=torch.zeros(1,2,3,device='cuda',dtype=torch.bfloat16)
i=torch.tensor([[[0],[99]]],device='cuda',dtype=torch.int64)
g=torch.ones(1,2,1,device='cuda')
w1=torch.ones(1,4,3,5,device='cuda');w2=torch.ones(1,4,5,3,device='cuda')
with torch.no_grad():
    token_routed_read_fused(q,i,g,w1,w2,trusted_route=False)
    torch.cuda.synchronize()
"""
        r=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True,timeout=90)
        self.assertNotEqual(r.returncode,0)
        self.assertTrue('route index out of bounds' in r.stderr or 'device-side assert' in r.stderr,
                        msg=r.stderr[-1000:])

    def test_selected_nan_even_with_zero_gate(self):
        q,idx,g,w1,w2,_=self.check(1,2,4,2,5,9,torch.int64,torch.float32)
        idx[:]=torch.tensor([0,1],device='cuda');g[:,:,0]=0.;w1[:,0]=float('nan')
        with torch.no_grad(): out=token_routed_read_fused(q,idx,g,w1,w2,trusted_route=True)
        self.assertTrue(torch.isnan(out).all())

if __name__=='__main__':unittest.main()
