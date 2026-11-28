import copy
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from torch import nn
from sparse_ttt.integrations.lingbot_vla2 import FastBank, attach, physical_feedback, token_read, _route

class Qwen2TokenMoeBlock(nn.Module):
    def __init__(self,width=8,experts=4,topk=2):
        super().__init__(); self.gate=nn.Linear(width,experts,bias=False)
        self.num_experts=experts; self.top_k=topk; self._router_activation='sigmoid'
        self.norm_topk_prob=True; self.routed_scaling_factor=4.
        self.register_buffer('e_score_correction_bias',torch.arange(experts).float()*0.01)
    def forward(self,x): return x*.99,self.gate(x.flatten(0,1).float())

class Model(nn.Module):
    def __init__(self): super().__init__(); self.blocks=nn.ModuleList([Qwen2TokenMoeBlock() for _ in range(36)])
    def forward(self,x):
        for block in self.blocks: x,_=block(x)
        return x

class IntegrationTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(91)
    def test_zero_and_nonzero_frozen_state(self):
        model=Model(); x=torch.randn(2,3,8)*0.01
        expected=model(x)
        zero=attach(model,SimpleNamespace(layers=[0,4],d=4,h=5,batch=2,scale=0.,backend='torch'))
        self.assertTrue(torch.equal(model(x),expected)); self.assertEqual(zero.read_calls[0],0); zero.close()
        side=attach(model,SimpleNamespace(layers=[0,4],d=4,h=5,batch=2,scale=0.1,backend='torch',track_reads=True))
        before={i:(b.w1.clone(),b.w2.clone()) for i,b in side.banks.items()}
        out=model(x); self.assertFalse(torch.equal(expected,out))
        self.assertEqual(side.read_calls,{0:1,4:1})
        for i,b in side.banks.items():
            self.assertTrue(torch.equal(b.w1,before[i][0]));self.assertTrue(torch.equal(b.w2,before[i][1]))
        side.reset(); self.assertEqual(side.read_calls,{0:0,4:0}); side.close()
        self.assertTrue(torch.equal(model(x),expected))
    def test_direct_external_route_is_checked_and_no_gather(self):
        bank=FastBank(torch.randn(1,4,4,5),torch.randn(1,4,5,4))
        q=torch.randn(1,3,4);ids=torch.tensor([[[0,1],[1,2],[2,3]]]);gates=torch.rand(1,3,2)
        import sparse_ttt.backends.tilelang.token_routed_read as direct
        observed=[]
        def fake(q,ids,gates,w1,w2,*,trusted_route=False):
            observed.append(trusted_route);return q.float()
        with patch.object(direct,'token_routed_read',side_effect=fake), \
             patch('sparse_ttt.integrations.lingbot_vla2._gather',side_effect=AssertionError('gather forbidden')):
            self.assertTrue(torch.equal(token_read(q,ids,gates,bank,backend='tilelang_direct'),q))
        self.assertEqual(observed,[False])

    def test_direct_hook_uses_private_topk_and_checks_expert_domain(self):
        import sparse_ttt.backends.tilelang.token_routed_read as direct
        model=Model(); x=torch.randn(1,3,8)*.1
        observed=[]
        def fake(q,ids,gates,w1,w2,*,trusted_route=False):
            observed.append((trusted_route,w1.shape[1],ids.shape[-1]))
            return q.float()*.1
        with patch.object(direct,'token_routed_read',side_effect=fake), \
             patch('sparse_ttt.integrations.lingbot_vla2._gather',side_effect=AssertionError('gather forbidden')):
            side=attach(model,SimpleNamespace(layers=[0,4],d=4,h=5,batch=1,scale=.1,backend='tilelang_direct'))
            out=model(x)
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertEqual(observed,[(True,4,2),(True,4,2)])
            side.banks[0].w1=side.banks[0].w1[:,:3]
            with self.assertRaisesRegex(ValueError,'expert domain'):model(x)
            side.close()

    def test_synthetic_feedback_is_explicit_and_transactional(self):
        model=Model(); side=attach(model,SimpleNamespace(layers=[0,4],d=4,h=5,batch=1,scale=.1,backend='torch'))
        x=torch.randn(1,3,8)*.01; before={i:b.w1.clone() for i,b in side.banks.items()}
        model(x)
        for i,b in side.banks.items(): self.assertTrue(torch.equal(before[i],b.w1))
        side.prepare_synthetic_feedback(tokens=3)
        side.feedback_synthetic(lr=.1,event_id=1)
        for i,b in side.banks.items():
            self.assertGreater((before[i]-b.w1).abs().max().item(),0.)
            self.assertEqual(b.last_event,1)
        snapshots={i:b.w1.clone() for i,b in side.banks.items()}
        with self.assertRaises(ValueError): side.feedback_synthetic(lr=.1,event_id=1)
        for i,b in side.banks.items(): self.assertTrue(torch.equal(snapshots[i],b.w1))
        side.close()

    def test_reset_discards_synthetic_feedback_for_previous_session(self):
        side=attach(Model(),SimpleNamespace(layers=[0,4],d=4,h=5,batch=1,scale=.1,backend='torch'))
        try:
            side.prepare_synthetic_feedback(tokens=3,seed=1)
            side.feedback_synthetic(lr=.1,event_id=1)
            side.reset()
            self.assertEqual(side.synthetic_observation,{})
            before={i:(b.w1.clone(),b.w2.clone(),b.last_event) for i,b in side.banks.items()}
            with self.assertRaisesRegex(RuntimeError,'prepare fixed synthetic feedback'):
                side.feedback_synthetic(lr=.1,event_id=2)
            for i,b in side.banks.items():
                w1,w2,event=before[i]
                self.assertTrue(torch.equal(b.w1,w1));self.assertTrue(torch.equal(b.w2,w2))
                self.assertEqual(b.last_event,event)
            side.prepare_synthetic_feedback(tokens=3,seed=2)
            side.feedback_synthetic(lr=.1,event_id=2)
            self.assertTrue(all(b.last_event==2 for b in side.banks.values()))
        finally: side.close()

    def test_original_topk_route_and_gate_semantics(self):
        block=Qwen2TokenMoeBlock(); x=torch.randn(2,3,8)
        for activation in ('sigmoid','softmax'):
            block._router_activation=activation
            logits=block.gate(x.flatten(0,1));actual_ids,actual_gate=_route(block,logits,2,3)
            scores=logits.sigmoid() if activation=='sigmoid' else torch.softmax(logits.float(),dim=1)
            expected_ids=(scores+block.e_score_correction_bias).topk(block.top_k,dim=1).indices
            expected=scores.gather(1,expected_ids)
            expected=expected/(expected.sum(1,keepdim=True)+1e-20)*block.routed_scaling_factor
            self.assertTrue(torch.equal(actual_ids.reshape(-1,2),expected_ids))
            torch.testing.assert_close(actual_gate.reshape(-1,2),expected)

    def test_feedback_mean_matches_autograd_repeated_across_tokens(self):
        B,E,T,K,D,H=2,4,3,2,3,4
        w1=torch.randn(B,E,D,H)*.1;w2=torch.randn(B,E,H,D)*.1
        q=torch.randn(B,T,D);target=torch.randn(B,T,D);g=torch.rand(B,T,K)
        ids=torch.tensor([[[0,1],[0,2],[1,2]],[[1,3],[1,2],[0,1]]])
        valid=torch.tensor([[True,True,False],[True,False,True]])
        a=w1.detach().clone().requires_grad_();b=w2.detach().clone().requires_grad_()
        row=torch.arange(B)[:,None,None].expand(B,T,K); aa=a[row,ids];bb=b[row,ids]
        h=torch.tanh(torch.einsum('btd,btkdh->btkh',q,aa))
        out=(torch.einsum('btkh,btkhd->btkd',h,bb)*g.unsqueeze(-1)).sum(2)
        loss=(.5*(out-target).square().sum(-1)*valid).sum(1)/valid.sum(1).clamp(min=1)
        da,db=torch.autograd.grad(loss.sum(),(a,b)); bank=FastBank(w1.clone(),w2.clone())
        physical_feedback(bank,q,ids,g,target,valid,lr=.1,event_id=0)
        torch.testing.assert_close(bank.w1,w1-.1*da,rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(bank.w2,w2-.1*db,rtol=1e-6,atol=1e-7)
        with self.assertRaises(ValueError):physical_feedback(bank,q,ids,g,target,valid,lr=.1,event_id=0)
    def test_bad_or_inactive_feedback_and_sessions(self):
        bank=FastBank(torch.randn(2,4,3,4)*.1,torch.randn(2,4,4,3)*.1)
        w1,w2=bank.w1.clone(),bank.w2.clone(); q=torch.randn(2,2,3);t=torch.randn(2,2,3)
        ids=torch.tensor([[[0,1],[1,2]],[[0,2],[1,3]]]);g=torch.rand(2,2,2)
        valid=torch.tensor([[True,True],[False,False]])
        q[1]=float('nan');t[1]=float('nan');g[1]=float('nan');ids[1]=99
        physical_feedback(bank,q,ids,g,t,valid,lr=.1,event_id=8)
        self.assertTrue(torch.equal(bank.w1[1],w1[1]));self.assertTrue(torch.equal(bank.w2[1],w2[1]))
        snapshot=bank.w1.clone();bad=ids.clone();bad[0,0]=torch.tensor([0,0])
        with self.assertRaises(ValueError):physical_feedback(bank,q,bad,g,t,valid,lr=.1,event_id=9)
        self.assertTrue(torch.equal(bank.w1,snapshot));self.assertEqual(bank.last_event,8)

if __name__=='__main__': unittest.main()
