import unittest
import copy
import importlib.util
from unittest.mock import patch
from types import SimpleNamespace
import torch
from torch import nn
from sparse_ttt.integrations.lingbot_vla2 import _route
from sparse_ttt.integrations.lingbot_reuse_route import attach

class Qwen2TokenMoeBlock(nn.Module):
    def __init__(self,experts=4,topk=2):
        super().__init__();self.num_experts=experts;self.top_k=topk
        self.gate=nn.Linear(8,experts,bias=False);self._router_activation='sigmoid'
        self.norm_topk_prob=True;self.routed_scaling_factor=4.
        self.register_buffer('e_score_correction_bias',torch.arange(experts).float()*.01)
    def forward(self,x):
        logits=self.gate(x.flatten(0,1).float())
        scores=logits.sigmoid() if self._router_activation=='sigmoid' else logits.softmax(-1)
        indices=torch.topk(scores+self.e_score_correction_bias,self.top_k,dim=-1).indices
        gates=scores.gather(1,indices)
        if self.norm_topk_prob:gates=gates/(gates.sum(-1,keepdim=True)+1e-20)
        gates=(gates*self.routed_scaling_factor).to(x.dtype)
        result=(x*.99,logits)
        if getattr(self,'_ttt_export_route',False):return (*result,indices,gates)
        return result
class Model(nn.Module):
    def __init__(self,experts=4,topk=2):super().__init__();self.blocks=nn.ModuleList([Qwen2TokenMoeBlock(experts,topk) for _ in range(36)])
    def forward(self,x):
        for block in self.blocks:x,_=block(x)
        return x
class RouteReuseTests(unittest.TestCase):
    def test_reconstruct_matches_export_for_sigmoid_softmax_bias_ties(self):
        torch.manual_seed(4);block=Qwen2TokenMoeBlock();x=torch.randn(2,3,8)
        for activation in ('sigmoid','softmax'):
            for tie in (False,True):
                block._router_activation=activation
                if tie:
                    with torch.no_grad():block.gate.weight.zero_();block.e_score_correction_bias.zero_()
                block._ttt_export_route=True
                _,logits,ids,gates=block(x);a,b=_route(block,logits,2,3)
                self.assertTrue(torch.equal(ids,a.flatten(0,1)))
                torch.testing.assert_close(gates,b.flatten(0,1).to(x.dtype))
    def test_zero_and_nonzero_no_reconstruct_and_close(self):
        torch.manual_seed(7);model=Model();x=torch.randn(1,3,8)*.1;original=model(x)
        h=attach(model,SimpleNamespace(layers=[0,4],d=4,h=5,batch=1,scale=0.,backend='torch',track_reads=True))
        self.assertTrue(torch.equal(model(x),original));h.scale=.1
        with patch('sparse_ttt.integrations.lingbot_vla2._route',side_effect=AssertionError('unexpected reroute')):
            actual=model(x)
        self.assertFalse(torch.equal(actual,original));self.assertEqual(h.read_calls,{0:1,4:1})
        h.close();self.assertTrue(torch.equal(model(x),original))
        self.assertFalse(hasattr(model.blocks[0],'_ttt_export_route'))
    def test_repeated_attach_rejected_without_removing_first_hook(self):
        m=Model();args=SimpleNamespace(layers=[0],d=4,h=5,batch=1,scale=.1,backend='torch')
        first=attach(m,args)
        with self.assertRaisesRegex(RuntimeError,'already exporting'):
            attach(m,args)
        self.assertTrue(m.blocks[0]._ttt_export_route);first.close()
        self.assertFalse(hasattr(m.blocks[0],'_ttt_export_route'))

    def test_opaque_branch_uses_exported_route_without_reconstruct(self):
        import sparse_ttt.backends.tilelang.token_routed_op as op
        m=Model();x=torch.randn(1,3,8)*.1;before=m(x);seen=[]
        def fake(q,ids,gates,w1,w2):
            seen.append((ids.shape,gates.shape));return q.float()*.1
        args=SimpleNamespace(layers=[0],d=4,h=5,batch=1,scale=.1,backend='tilelang_opaque')
        with patch.object(op,'token_routed_read_op',side_effect=fake):
            h=attach(m,args);out=m(x);h.close()
        self.assertEqual(seen,[(torch.Size([1,3,2]),torch.Size([1,3,2]))])
        self.assertFalse(torch.equal(before,out))

    def test_existing_false_flag_restored_after_close(self):
        m=Model();m.blocks[0]._ttt_export_route=False
        h=attach(m,SimpleNamespace(layers=[0],d=4,h=5,batch=1,scale=0.,backend='torch'))
        self.assertTrue(m.blocks[0]._ttt_export_route);h.close()
        self.assertIn('_ttt_export_route',m.blocks[0].__dict__)
        self.assertIs(m.blocks[0]._ttt_export_route,False)

    def test_unpatched_fails_loudly(self):
        model=Model()
        with patch.object(Qwen2TokenMoeBlock,'forward',lambda self,x:(x,None)):
            with self.assertRaisesRegex(RuntimeError,'route-export'):attach(model,SimpleNamespace(layers=[0],d=4,h=5,batch=1,backend='torch'))

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None,'requires CUDA + TileLang')
    def test_cuda_exact_route_matches_reconstructed_token_ttt(self):
        from sparse_ttt.integrations.lingbot_vla2 import attach as attach_reconstructed
        torch.manual_seed(19); m1=Model(32,4).cuda(); m2=copy.deepcopy(m1); x=torch.randn(2,51,8,device='cuda')*.05
        args=SimpleNamespace(layers=[0,4],d=128,h=256,batch=2,scale=.1,seed=123,backend='tilelang_direct',track_reads=True)
        a=attach_reconstructed(m1,args);b=attach(m2,args)
        with torch.no_grad():y1=m1(x);y2=m2(x)
        torch.testing.assert_close(y1,y2,atol=1e-5,rtol=1e-5)
        self.assertEqual(a.read_calls,{0:1,4:1});self.assertEqual(b.read_calls,{0:1,4:1})
        a.close();b.close()

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None,'requires CUDA + TileLang')
    def test_cuda_opaque_route_matches_direct(self):
        torch.manual_seed(23);m1=Model(32,4).cuda();m2=copy.deepcopy(m1)
        x=torch.randn(2,51,8,device='cuda')*.05
        common=dict(layers=[0,4],d=128,h=256,batch=2,scale=.1,seed=123,track_reads=True)
        a=attach(m1,SimpleNamespace(backend='tilelang_direct',**common))
        b=attach(m2,SimpleNamespace(backend='tilelang_opaque',**common))
        with torch.no_grad(): y1=m1(x);y2=m2(x)
        torch.testing.assert_close(y1,y2,atol=1e-5,rtol=1e-5)
        self.assertEqual(a.read_calls,{0:1,4:1});self.assertEqual(b.read_calls,{0:1,4:1})
        a.close();b.close()

if __name__=='__main__':unittest.main()
