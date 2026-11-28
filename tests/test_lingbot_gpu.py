import unittest
import torch
from sparse_ttt.integrations.lingbot_vla2 import FastBank, token_read, physical_feedback

@unittest.skipUnless(torch.cuda.is_available(),'requires CUDA')
class TokenRoutedGpuTests(unittest.TestCase):
    def test_tilelang_token_read_same_state_per_session(self):
        torch.manual_seed(32)
        b,t,e,k,d,h=2,5,32,4,17,19
        state=FastBank(torch.randn(b,e,d,h,device='cuda')*.1,torch.randn(b,e,h,d,device='cuda')*.1)
        q=torch.randn(b,t,d,device='cuda'); ids=torch.rand(b,t,e,device='cuda').topk(k,dim=-1).indices
        gates=torch.rand(b,t,k,device='cuda')
        a=token_read(q,ids,gates,state,backend='tilelang')
        b_ref=token_read(q,ids,gates,state,backend='torch')
        torch.testing.assert_close(a,b_ref,atol=.008,rtol=.03)
        self.assertGreater(a.abs().max().item(),0.)

    def test_full_lingbot_shape_shared_expert_and_session_isolation(self):
        torch.manual_seed(513)
        batch,tokens,experts,k,d,h=2,51,32,4,128,256
        bank=FastBank(torch.randn(batch,experts,d,h,device='cuda')*.02,
                      torch.randn(batch,experts,h,d,device='cuda')*.02)
        q=torch.randn(batch,tokens,d,device='cuda')*.1
        # Repeated expert IDs across tokens, top-k distinct within each token.
        ids=torch.tensor([0,1,2,3],device='cuda').expand(batch,tokens,k).contiguous()
        gates=torch.rand(batch,tokens,k,device='cuda')
        actual=token_read(q,ids,gates,bank,backend='tilelang')
        expected=token_read(q,ids,gates,bank,backend='torch')
        torch.testing.assert_close(actual,expected,atol=.005,rtol=.03)
        self.assertGreater(actual.abs().max().item(),0.)
        bank.w1[0,0].add_(.1)
        after=token_read(q,ids,gates,bank,backend='tilelang')
        torch.testing.assert_close(after[1],actual[1],rtol=0,atol=0)
        self.assertGreater((after[0]-actual[0]).abs().max().item(),0.)

    def test_direct_lingbot_shape_no_gather_and_private_route(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from torch import nn
        from sparse_ttt.integrations.lingbot_vla2 import attach
        class Qwen2TokenMoeBlock(nn.Module):
            def __init__(self):
                super().__init__();self.gate=nn.Linear(768,32,bias=False)
                self.num_experts=32;self.top_k=4;self._router_activation='sigmoid'
                self.norm_topk_prob=True;self.routed_scaling_factor=4.
                self.register_buffer('e_score_correction_bias',torch.zeros(32))
            def forward(self,x):return x*.99,self.gate(x.flatten(0,1).float())
        class Model(nn.Module):
            def __init__(self):super().__init__();self.blocks=nn.ModuleList([Qwen2TokenMoeBlock() for _ in range(36)])
            def forward(self,x):
                for block in self.blocks:x,_=block(x)
                return x
        torch.manual_seed(909);model=Model().cuda().eval();x=torch.randn(1,51,768,device='cuda')*.1
        with torch.no_grad():
            expected=model(x)
            handle=attach(model,SimpleNamespace(layers=[0,4],d=128,h=256,batch=1,scale=.1,backend='tilelang_direct',track_reads=True))
            with patch('sparse_ttt.integrations.lingbot_vla2._gather',side_effect=AssertionError('direct read must not gather')):
                out=model(x)
            self.assertGreater((out-expected).abs().max().item(),0.)
            self.assertEqual(handle.read_calls,{0:1,4:1})
            self.assertTrue(bool(torch.isfinite(out).all()))
            handle.close()

    def test_invalid_token_nan_does_not_contaminate_other_sessions(self):
        torch.manual_seed(99);device='cuda';B,T,E,K,D,H=2,3,4,2,3,4
        bank=FastBank(torch.randn(B,E,D,H,device=device)*.1,torch.randn(B,E,H,D,device=device)*.1)
        original1=bank.w1.clone();original2=bank.w2.clone()
        q=torch.randn(B,T,D,device=device);target=torch.randn_like(q);gates=torch.rand(B,T,K,device=device)
        ids=torch.tensor([[[0,1],[1,2],[0,3]],[[0,1],[0,2],[1,3]]],device=device)
        valid=torch.tensor([[True,True,True],[False,False,False]],device=device)
        q[1]=float('nan'); target[1]=float('nan'); gates[1]=float('nan'); ids[1]=-1
        physical_feedback(bank,q,ids,gates,target,valid,lr=.1,event_id=0)
        self.assertTrue(torch.equal(bank.w1[1],original1[1]));self.assertTrue(torch.equal(bank.w2[1],original2[1]))
        self.assertTrue(bool(torch.isfinite(bank.w1[0]).all()))
        self.assertGreater((bank.w1[0]-original1[0]).abs().max().item(),0.)

    def test_gpu_feedback_matches_autograd(self):
        torch.manual_seed(124)
        B,E,T,K,D,H=2,4,3,2,3,4;dev='cuda'
        w1=torch.randn(B,E,D,H,device=dev)*.1;w2=torch.randn(B,E,H,D,device=dev)*.1
        q=torch.randn(B,T,D,device=dev);target=torch.randn(B,T,D,device=dev);g=torch.rand(B,T,K,device=dev)
        ids=torch.tensor([[[0,1],[0,2],[1,2]],[[1,3],[1,2],[0,1]]],device=dev)
        valid=torch.tensor([[True,True,False],[True,False,True]],device=dev)
        a=w1.detach().clone().requires_grad_();b=w2.detach().clone().requires_grad_()
        row=torch.arange(B,device=dev)[:,None,None].expand(B,T,K); aa=a[row,ids];bb=b[row,ids]
        h=torch.tanh(torch.einsum('btd,btkdh->btkh',q,aa))
        out=(torch.einsum('btkh,btkhd->btkd',h,bb)*g.unsqueeze(-1)).sum(2)
        loss=(.5*(out-target).square().sum(-1)*valid).sum(1)/valid.sum(1).clamp(min=1)
        da,db=torch.autograd.grad(loss.sum(),(a,b));bank=FastBank(w1.clone(),w2.clone())
        physical_feedback(bank,q,ids,g,target,valid,lr=.1,event_id=0)
        torch.testing.assert_close(bank.w1,w1-.1*da,rtol=1e-5,atol=1e-7)
        torch.testing.assert_close(bank.w2,w2-.1*db,rtol=1e-5,atol=1e-7)
        self.assertGreater((bank.w1-w1).abs().max().item(),0.)

if __name__=='__main__': unittest.main()
