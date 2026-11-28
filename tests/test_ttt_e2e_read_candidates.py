"""CPU/CUDA derivative and inactive-state checks for experimental reads."""
import os
import unittest
import torch

from sparse_ttt.integrations.lingbot_e2e_reference import token_routed_read
from sparse_ttt.integrations.ttt_e2e_read_candidates import (
    token_routed_read_checkpointed, token_routed_read_dense,
)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(501)
        self.device=torch.device(os.environ.get('TTT_REFERENCE_TEST_DEVICE','cpu'))
        self.q=torch.randn(2,3,4,device=self.device,dtype=torch.double,requires_grad=True)
        self.ids=torch.tensor([[[0,1],[1,2],[2,0]],[[1,0],[0,2],[1,2]]],device=self.device)
        self.gates=torch.randn(2,3,2,device=self.device,dtype=torch.double,requires_grad=True)
        self.w1=torch.randn(2,4,4,5,device=self.device,dtype=torch.double,requires_grad=True)
        self.w2=torch.randn(2,4,5,4,device=self.device,dtype=torch.double,requires_grad=True)
        self.inputs=(self.q,self.gates,self.w1,self.w2)
        self.probe=torch.randn(2,3,4,device=self.device,dtype=torch.double)
        self.dirs=tuple(torch.randn_like(x) for x in self.inputs)

    def calc(self,fn):
        out=fn(self.q,self.ids,self.gates,self.w1,self.w2)
        grads=torch.autograd.grad((out*self.probe).sum(),self.inputs,create_graph=True)
        hv=torch.autograd.grad(grads,self.inputs,grad_outputs=self.dirs)
        return (out,*grads,*hv)

    def test_values_vjp_hvp_against_gather(self):
        reference=self.calc(token_routed_read)
        for fn in (token_routed_read_dense,token_routed_read_checkpointed):
            for result,ref in zip(self.calc(fn),reference):
                torch.testing.assert_close(result,ref,rtol=2e-10,atol=2e-10)

    def test_inactive_nan_bank_does_not_contaminate(self):
        # Expert 3 is never selected for either session.
        with torch.no_grad():
            self.w1[:,3].fill_(float('nan')); self.w2[:,3].fill_(float('nan'))
        expected=token_routed_read(self.q,self.ids,self.gates,self.w1,self.w2)
        for fn in (token_routed_read_dense,token_routed_read_checkpointed):
            got=fn(self.q,self.ids,self.gates,self.w1,self.w2)
            torch.testing.assert_close(got,expected)
            self.assertTrue(bool(torch.isfinite(got).all()))
            grads=torch.autograd.grad(got.sum(),self.inputs,retain_graph=True)
            self.assertTrue(all(bool(torch.isfinite(x).all()) for x in grads))

    def test_cross_token_unselected_overflow_does_not_contaminate(self):
        # Expert 0 is only selected by q=0, where its output/first derivatives
        # are finite. Evaluating it for the *other* token would overflow in
        # FP32 and make an unsafe (values * 0) combine return NaN.
        q=torch.tensor([[[0.],[100.]]],device=self.device,requires_grad=True)
        ids=torch.tensor([[[0],[1]]],device=self.device)
        gates=torch.ones((1,2,1),device=self.device,requires_grad=True)
        w1=torch.tensor([[[[.01,.01]],[[.01,.01]]]],device=self.device,requires_grad=True)
        w2=torch.tensor([[[[3e38],[3e38]],[[1.],[1.]]]],device=self.device,requires_grad=True)
        inputs=(q,gates,w1,w2)
        expected=token_routed_read(q,ids,gates,w1,w2)
        got=token_routed_read_dense(q,ids,gates,w1,w2)
        self.assertTrue(bool(torch.isfinite(expected).all()))
        self.assertTrue(bool(torch.isfinite(got).all()))
        torch.testing.assert_close(got,expected)
        a=torch.autograd.grad(expected.sum(),inputs,retain_graph=True)
        b=torch.autograd.grad(got.sum(),inputs)
        for actual,ref in zip(b,a):
            self.assertTrue(bool(torch.isfinite(actual).all()))
            torch.testing.assert_close(actual,ref,rtol=1e-5,atol=1e-6)

    def test_dense_rejects_nonfinite_selected_state_on_cpu(self):
        if self.device.type!='cpu':
            self.skipTest('CUDA device assertion invalidates context; CPU checks failure path')
        with torch.no_grad(): self.w1[0,0,0,0]=float('nan')
        with self.assertRaisesRegex(RuntimeError,'finite queries'):
            token_routed_read_dense(self.q,self.ids,self.gates,self.w1,self.w2)


if __name__=='__main__':
    unittest.main()
