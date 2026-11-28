"""Tests for strict FP32 local-feedback TileLang candidate; no meta-grad."""
import importlib.util
import unittest
import torch
from sparse_ttt.backends.tilelang.token_feedback_candidate import physical_feedback_tilelang
from sparse_ttt.integrations.lingbot_vla2 import FastBank, physical_feedback

HAS_GPU=torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None

class Validation(unittest.TestCase):
    def test_rejects_cpu_and_stale_event(self):
        w1=torch.zeros(1,2,3,4);w2=torch.zeros(1,2,4,3);bank=FastBank(w1,w2)
        q=torch.zeros(1,2,3);idx=torch.zeros(1,2,1,dtype=torch.long)
        g=torch.ones(1,2,1);target=q.clone();valid=torch.ones(1,2,dtype=torch.bool)
        with self.assertRaisesRegex(ValueError,'CUDA'):physical_feedback_tilelang(bank,q,idx,g,target,valid,lr=.1,event_id=0)
        with self.assertRaisesRegex(ValueError,'monotonically'):physical_feedback_tilelang(bank,q,idx,g,target,valid,lr=.1,event_id=-1)

@unittest.skipUnless(HAS_GPU,'requires CUDA and TileLang')
class CudaFeedback(unittest.TestCase):
    def sample(self,B,T,E,K,D,H):
        torch.manual_seed(77)
        w1=torch.randn(B,E,D,H,device='cuda')*.04;w2=torch.randn(B,E,H,D,device='cuda')*.04
        q=torch.randn(B,T,D,device='cuda')*.5;target=torch.randn(B,T,D,device='cuda')*.5
        idx=torch.rand(B,T,E,device='cuda').topk(K,dim=-1).indices
        g=torch.rand(B,T,K,device='cuda');valid=torch.ones(B,T,dtype=torch.bool,device='cuda')
        return w1,w2,q,idx,g,target,valid

    def compare(self,w1,w2,q,idx,g,target,valid,lr=.3):
        ref=FastBank(w1.clone(),w2.clone());actual=FastBank(w1.clone(),w2.clone())
        with torch.no_grad():
            physical_feedback(ref,q,idx,g,target,valid,lr=lr,event_id=0)
            physical_feedback_tilelang(actual,q,idx,g,target,valid,lr=lr,event_id=0)
        torch.testing.assert_close(actual.w1,ref.w1,atol=1e-6,rtol=2e-5,equal_nan=True)
        torch.testing.assert_close(actual.w2,ref.w2,atol=1e-6,rtol=2e-5,equal_nan=True)
        # Deltas catch vacuous equality of nearly unchanged W values.
        torch.testing.assert_close(actual.w1-w1,ref.w1-w1,atol=2e-7,rtol=5e-4,equal_nan=True)
        torch.testing.assert_close(actual.w2-w2,ref.w2-w2,atol=2e-7,rtol=5e-4,equal_nan=True)
        self.assertEqual(actual.last_event,0)
        return ref,actual

    def test_repeated_experts_and_different_session_counts(self):
        w1,w2,q,idx,g,target,valid=self.sample(2,5,4,2,3,4)
        idx[:]=torch.tensor([0,1],device='cuda');valid[0,2:]=False;valid[1,4:]=False
        self.compare(w1,w2,q,idx,g,target,valid)

    def test_invalid_lane_nan_and_unselected_nan(self):
        w1,w2,q,idx,g,target,valid=self.sample(2,3,4,2,5,7)
        idx[0]=torch.tensor([0,1],device='cuda');valid[1]=False
        q[1]=float('nan');target[1]=float('nan');g[1]=float('nan');idx[1]=99
        w1[0,2:]=float('nan');w2[0,2:]=float('nan')
        self.compare(w1,w2,q,idx,g,target,valid)

    def test_all_invalid_event_is_noop_and_consumed(self):
        w1,w2,q,idx,g,target,valid=self.sample(1,3,4,2,3,4)
        valid[:]=False;q[:]=float('nan');target[:]=float('nan');g[:]=float('nan');idx[:]=99
        _,actual=self.compare(w1,w2,q,idx,g,target,valid)
        self.assertTrue(torch.equal(actual.w1,w1));self.assertTrue(torch.equal(actual.w2,w2))

    def test_failed_validation_is_transactional(self):
        w1,w2,q,idx,g,target,valid=self.sample(1,2,4,2,3,4)
        bank=FastBank(w1.clone(),w2.clone());old1=bank.w1.clone();old2=bank.w2.clone()
        idx[0,0]=torch.tensor([1,1],device='cuda')
        with self.assertRaisesRegex(ValueError,'duplicate'):physical_feedback_tilelang(bank,q,idx,g,target,valid,lr=.2,event_id=0)
        self.assertEqual(bank.last_event,-1);self.assertTrue(torch.equal(bank.w1,old1));self.assertTrue(torch.equal(bank.w2,old2))
        idx[0,0,0]=99
        with self.assertRaisesRegex(ValueError,'out of bounds'):physical_feedback_tilelang(bank,q,idx,g,target,valid,lr=.2,event_id=0)
        idx[0,0]=torch.tensor([0,1],device='cuda');g[0,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):physical_feedback_tilelang(bank,q,idx,g,target,valid,lr=.2,event_id=0)
        self.assertEqual(bank.last_event,-1);self.assertTrue(torch.equal(bank.w1,old1));self.assertTrue(torch.equal(bank.w2,old2))

    def test_target_shape(self):
        w1,w2,q,idx,g,target,valid=self.sample(1,51,32,4,128,256)
        self.compare(w1,w2,q,idx,g,target,valid,lr=.01)

if __name__=='__main__':unittest.main()
