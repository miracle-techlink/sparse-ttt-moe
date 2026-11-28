"""CPU tests for route-export plus staged feedback composition."""
import copy
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from sparse_ttt.integrations.lingbot_vla2 import physical_feedback
from sparse_ttt.integrations.lingbot_reuse_route_feedback_tiled import attach


class Qwen2TokenMoeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=nn.Linear(8,4,bias=False);self.num_experts=4;self.top_k=2

    def forward(self,x):
        logits=self.gate(x.flatten(0,1));gates,ids=logits.sigmoid().topk(2,dim=-1)
        if getattr(self,'_ttt_export_route',False):
            return x,logits,ids,gates
        return x,logits


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.blocks=nn.ModuleList([Qwen2TokenMoeBlock() for _ in range(36)])


def options(**kw):
    return SimpleNamespace(layers=[0,4],d=4,h=5,batch=2,scale=.1,backend='torch',
                           capture_feedback=True,**kw)


class CombinedRouteFeedbackTests(unittest.TestCase):
    def test_capture_real_exported_route_and_default_feedback(self):
        model=Model();h=attach(model,options())
        try:
            self.assertEqual(h.feedback_backend,'torch')
            x=torch.randn(2,3,8)
            for layer in h.layers:
                logits=model.blocks[layer].gate(x.flatten(0,1))
                expected_g,expected_i=logits.sigmoid().topk(2,dim=-1)
                self.assertEqual(len(model.blocks[layer](x)),2)
                _,ids,g=h.last_observation[layer]
                torch.testing.assert_close(ids,expected_i.reshape(2,3,2))
                torch.testing.assert_close(g,expected_g.reshape(2,3,2))
            h.feedback_synthetic(lr=.03,event_id=7)
            self.assertEqual([h.banks[i].last_event for i in h.layers],[7,7])
        finally:
            h.close()
        self.assertTrue(all('_ttt_export_route' not in b.__dict__ for b in model.blocks))

    def test_tiled_dispatch_and_second_layer_failure_rolls_back(self):
        h=attach(Model(),options(feedback_backend='tilelang'))
        try:
            x=torch.randn(2,3,8)
            for i in h.layers:h.model.blocks[i](x)
            obs={}
            for i,(q,ids,g) in h.last_observation.items():
                obs[i]=(q,ids,g,torch.randn_like(q),torch.ones(q.shape[:2],dtype=torch.bool))
            calls=[]
            def simulated(bank,*values,**kw):
                calls.append(kw['event_id']);return physical_feedback(bank,*values,**kw)
            with patch('sparse_ttt.backends.tilelang.token_feedback_candidate.physical_feedback_tilelang',simulated):
                h.feedback_event(obs,lr=.03,event_id=1)
                saved={i:(b.w1.clone(),b.w2.clone(),b.last_event) for i,b in h.banks.items()}
                q,ids,g,target,valid=obs[4];bad=ids.clone();bad[0,0,1]=bad[0,0,0]
                obs[4]=(q,bad,g,target,valid)
                with self.assertRaisesRegex(ValueError,'duplicate'):h.feedback_event(obs,lr=.03,event_id=2)
            self.assertEqual(calls,[1,1,2,2])
            for i,b in h.banks.items():
                self.assertTrue(torch.equal(b.w1,saved[i][0]));self.assertTrue(torch.equal(b.w2,saved[i][1]))
                self.assertEqual(b.last_event,saved[i][2])
        finally:h.close()


HAS_GPU=torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None
@unittest.skipUnless(HAS_GPU,'requires CUDA and TileLang')
class GpuCombinedRouteFeedbackTests(unittest.TestCase):
    @torch.no_grad()
    def test_direct_read_exported_route_and_tiled_feedback(self):
        torch.manual_seed(23);m=Model().cuda();m2=copy.deepcopy(m)
        ref=attach(m,options(feedback_backend='torch'))
        candidate_options=options(feedback_backend='tilelang');candidate_options.backend='tilelang_direct'
        candidate=attach(m2,candidate_options)
        try:
            x=torch.randn(2,5,8,device='cuda')
            for i in ref.layers:
                a,_=m.blocks[i](x);b,_=m2.blocks[i](x)
                torch.testing.assert_close(b,a,atol=1e-5,rtol=1e-4)
            ref.feedback_synthetic(lr=.05,event_id=1)
            candidate.feedback_synthetic(lr=.05,event_id=1)
            for i in ref.layers:
                torch.testing.assert_close(candidate.banks[i].w1,ref.banks[i].w1,atol=1e-6,rtol=2e-5)
                torch.testing.assert_close(candidate.banks[i].w2,ref.banks[i].w2,atol=1e-6,rtol=2e-5)
            saved={i:(b.w1.clone(),b.w2.clone(),b.last_event) for i,b in candidate.banks.items()}
            q,ids,g=candidate.last_observation[4];bad=ids.clone();bad[0,0,1]=bad[0,0,0]
            candidate.last_observation[4]=(q,bad,g)
            with self.assertRaisesRegex(ValueError,'duplicate'):
                candidate.feedback_synthetic(lr=.05,event_id=2)
            for i,b in candidate.banks.items():
                self.assertTrue(torch.equal(b.w1,saved[i][0]));self.assertTrue(torch.equal(b.w2,saved[i][1]))
                self.assertEqual(b.last_event,saved[i][2])
        finally:ref.close();candidate.close()


if __name__=='__main__':unittest.main()
