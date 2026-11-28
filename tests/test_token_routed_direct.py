"""GPU tests for the optional direct-bank read candidate (no training)."""
import importlib.util
import unittest
import torch
from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
from sparse_ttt.integrations.lingbot_vla2 import FastBank, token_read

HAS_GPU=torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None


@unittest.skipUnless(HAS_GPU,'requires CUDA + TileLang')
class DirectBankReadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(405)

    def check_case(self,b,t,e,k,d,h,qtype,gtype,itype):
        dev='cuda'
        q=(torch.randn(b,t,d,device=dev)*.2).to(qtype)
        ids=torch.randint(e,(b,t,k),device=dev,dtype=itype)
        gates=torch.rand(b,t,k,device=dev,dtype=torch.float32).to(gtype)
        w1=torch.randn(b,e,d,h,device=dev)*.05
        w2=torch.randn(b,e,h,d,device=dev)*.05
        with torch.no_grad():
            actual=token_routed_read(q,ids,gates,w1,w2)
            gold=token_read(q,ids,gates,FastBank(w1,w2),backend='torch')
        self.assertEqual(actual.shape,(b,t,d)); self.assertEqual(actual.dtype,torch.float32)
        torch.testing.assert_close(actual,gold,atol=.005,rtol=.03)
        return q,ids,gates,w1,w2,actual

    def test_irregular_shapes_and_repeated_experts_across_tokens(self):
        self.check_case(2,5,4,2,7,11,torch.float32,torch.float32,torch.int64)
        self.check_case(1,4,5,3,13,17,torch.bfloat16,torch.bfloat16,torch.int32)

    def test_unselected_nan_and_sessions_do_not_mix(self):
        q,ids,g,w1,w2,_=self.check_case(2,3,4,2,5,9,torch.float32,torch.float32,torch.int64)
        ids[:]=torch.tensor([0,1],device='cuda')
        w1[:,2:]=float('nan');w2[:,2:]=float('nan')
        with torch.no_grad():
            before=token_routed_read(q,ids,g,w1,w2,trusted_route=True)
            gold=token_read(q,ids,g,FastBank(w1,w2),backend='torch')
            w1[0,0].add_(1.)
            after=token_routed_read(q,ids,g,w1,w2,trusted_route=True)
        self.assertTrue(torch.isfinite(before).all())
        torch.testing.assert_close(before,gold,atol=.005,rtol=.03)
        torch.testing.assert_close(after[1],before[1],atol=0,rtol=0)
        self.assertGreater((after[0]-before[0]).abs().max().item(),0.)

    def test_selected_nan_propagates_and_zero_gate_does_not_hide_it(self):
        q,ids,g,w1,w2,_=self.check_case(1,2,4,2,5,9,torch.float32,torch.float32,torch.int64)
        ids[:]=torch.tensor([0,1],device='cuda');g[:,:,0]=0.
        w1[:,0]=float('nan')
        with torch.no_grad():
            actual=token_routed_read(q,ids,g,w1,w2,trusted_route=True)
            gold=token_read(q,ids,g,FastBank(w1,w2),backend='torch')
        self.assertTrue(torch.isnan(actual).all());self.assertTrue(torch.isnan(gold).all())

    def test_training_rejected_and_state_not_mutated(self):
        q,ids,g,w1,w2,_=self.check_case(1,2,3,2,4,6,torch.float32,torch.float32,torch.int64)
        original1=w1.clone();original2=w2.clone()
        with self.assertRaisesRegex(RuntimeError,'inference-only'):
            token_routed_read(q.requires_grad_(),ids,g,w1,w2)
        self.assertTrue(torch.equal(original1,w1));self.assertTrue(torch.equal(original2,w2))

if __name__=='__main__': unittest.main()
