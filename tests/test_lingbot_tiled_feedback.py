"""Layer-staged feedback backend integration tests; no real robot or training."""
import copy
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from sparse_ttt.integrations.lingbot_vla2 import attach as old_attach
from sparse_ttt.integrations.lingbot_vla2 import physical_feedback
from sparse_ttt.integrations.lingbot_vla2_feedback_tiled import attach

class Qwen2TokenMoeBlock(nn.Module):
    def __init__(self):
        super().__init__();self.gate=nn.Linear(8,4,bias=False);self.num_experts=4;self.top_k=2
        self._router_activation='sigmoid';self.norm_topk_prob=True;self.routed_scaling_factor=4.
        self.register_buffer('e_score_correction_bias',torch.zeros(4))
    def forward(self,x):return x,self.gate(x.flatten(0,1).float())
class Model(nn.Module):
    def __init__(self):super().__init__();self.blocks=nn.ModuleList([Qwen2TokenMoeBlock() for _ in range(36)])


def args(**kwargs):
    return SimpleNamespace(layers=[0,4],d=4,h=5,batch=2,scale=.1,backend='torch',**kwargs)

class StagedFeedbackTests(unittest.TestCase):
    def test_default_torch_matches_original_synthetic(self):
        torch.manual_seed(1);model=Model();other=copy.deepcopy(model)
        old=old_attach(model,args());new=attach(other,args())
        self.assertEqual(new.feedback_backend,'torch')
        try:
            old.prepare_synthetic_feedback(tokens=3,seed=321)
            new.prepare_synthetic_feedback(tokens=3,seed=321)
            old.feedback_synthetic(lr=.03,event_id=7);new.feedback_synthetic(lr=.03,event_id=7)
            for i in new.layers:
                torch.testing.assert_close(new.banks[i].w1,old.banks[i].w1,atol=0,rtol=0)
                torch.testing.assert_close(new.banks[i].w2,old.banks[i].w2,atol=0,rtol=0)
                self.assertEqual(new.banks[i].last_event,7)
        finally:old.close();new.close()

    def test_all_layers_rollback_if_second_fails(self):
        h=attach(Model(),args());h.prepare_synthetic_feedback(tokens=3)
        saved={i:(b.w1.clone(),b.w2.clone(),b.last_event) for i,b in h.banks.items()}
        try:
            q,idx,g=h.synthetic_observation[4]
            bad=idx.clone();bad[0,0,1]=bad[0,0,0];h.synthetic_observation[4]=(q,bad,g)
            with self.assertRaisesRegex(ValueError,'duplicate'):h.feedback_synthetic(lr=.1,event_id=0)
            for i,b in h.banks.items():
                self.assertTrue(torch.equal(b.w1,saved[i][0]));self.assertTrue(torch.equal(b.w2,saved[i][1]));self.assertEqual(b.last_event,saved[i][2])
        finally:h.close()

    def test_backend_explicit_and_real_event_targets(self):
        h=attach(Model(),args(feedback_backend='tilelang'));h.prepare_synthetic_feedback(tokens=3)
        obs={}
        for i,(q,idx,g) in h.synthetic_observation.items():
            obs[i]=(q,idx,g,torch.randn_like(q),torch.ones(q.shape[:2],dtype=torch.bool))
        calls=[]
        def simulated(bank,*values,**kwargs):
            calls.append(kwargs['event_id']);return physical_feedback(bank,*values,**kwargs)
        try:
            with patch('sparse_ttt.backends.tilelang.token_feedback_candidate.physical_feedback_tilelang',simulated):
                h.feedback_event(obs,lr=.1,event_id=2)
            self.assertEqual(calls,[2,2]);self.assertEqual([h.banks[i].last_event for i in h.layers],[2,2])
            with self.assertRaisesRegex(ValueError,'every selected layer'):h.feedback_event({0:obs[0]},lr=.1,event_id=3)
            with self.assertRaisesRegex(ValueError,'monotonically'):
                with patch('sparse_ttt.backends.tilelang.token_feedback_candidate.physical_feedback_tilelang',simulated):h.feedback_event(obs,lr=.1,event_id=2)
        finally:h.close()

    def test_invalid_backend_rejected_before_hooks(self):
        m=Model()
        with self.assertRaisesRegex(ValueError,'feedback_backend'):attach(m,args(feedback_backend='bad'))
        self.assertTrue(all(not block._forward_hooks for block in m.blocks))

HAS_GPU=torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None
@unittest.skipUnless(HAS_GPU,'requires CUDA and TileLang')
class GpuStagedFeedbackTests(unittest.TestCase):
    def test_two_layer_tiled_matches_torch_and_no_partial_commit(self):
        torch.manual_seed(20);m=Model().cuda();m2=copy.deepcopy(m)
        ref=attach(m,args(feedback_backend='torch'));candidate=attach(m2,args(feedback_backend='tilelang'))
        try:
            ref.prepare_synthetic_feedback(tokens=5,seed=77);candidate.prepare_synthetic_feedback(tokens=5,seed=77)
            ref.feedback_synthetic(lr=.05,event_id=1);candidate.feedback_synthetic(lr=.05,event_id=1)
            for i in ref.layers:
                torch.testing.assert_close(candidate.banks[i].w1,ref.banks[i].w1,atol=1e-6,rtol=2e-5)
                torch.testing.assert_close(candidate.banks[i].w2,ref.banks[i].w2,atol=1e-6,rtol=2e-5)
            saved={i:(b.w1.clone(),b.w2.clone(),b.last_event) for i,b in candidate.banks.items()}
            q,idx,g=candidate.synthetic_observation[4];bad=idx.clone();bad[0,0,1]=bad[0,0,0]
            candidate.synthetic_observation[4]=(q,bad,g)
            with self.assertRaisesRegex(ValueError,'duplicate'):candidate.feedback_synthetic(lr=.1,event_id=2)
            for i,b in candidate.banks.items():
                self.assertTrue(torch.equal(b.w1,saved[i][0]));self.assertTrue(torch.equal(b.w2,saved[i][1]));self.assertEqual(b.last_event,saved[i][2])
        finally:ref.close();candidate.close()

if __name__=='__main__':unittest.main()
