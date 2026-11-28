"""CPU checks for stable-grouped MoE and exact token/slot ordering."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result


ROOT=Path(__file__).resolve().parents[1]/'benchmarks'
BENCH=module('lingbot_e2e_grouping_test',ROOT/'benchmark_lingbot_e2e_reference.py')
CAND=module('lingbot_grouped_candidate_test',ROOT/'moe_grouped_routes_candidate.py')


def setup(dtype,seed):
    g=torch.Generator().manual_seed(seed)
    n,e,d,h,k=11,8,6,9,4
    sample=lambda *shape:torch.randn(*shape,generator=g,dtype=torch.float64).to(dtype)
    class Experts:pass
    Experts.forward=lambda *args,**kwargs:None
    package=SimpleNamespace(Qwen2FusedExperts=Experts,robby_moe_forward=object())
    BENCH.use_eager_fused_reference(package)
    experts=Experts()
    experts.gate_proj=sample(e,h,d);experts.up_proj=sample(e,h,d);experts.down_proj=sample(e,d,h)
    x=sample(n,d); logits=sample(n,e)
    indices=logits.topk(k,dim=-1).indices
    weights=torch.rand((n,k),generator=g,dtype=torch.float64).to(dtype)
    probe=sample(n,d); direction_x=sample(n,d); direction_g=sample(n,k)
    return experts,x,indices,weights,probe,direction_x,direction_g


def evaluate(kind,experts,x,indices,weights,probe,dx,dg):
    x=x.detach().requires_grad_();weights=weights.detach().requires_grad_()
    if kind=='original':
        out=experts.forward(module=None,num_experts=experts.gate_proj.shape[0],
                            routing_weights=weights,selected_experts=indices,hidden_states=x)
    else:
        out=CAND.grouped_routes_forward(experts,routing_weights=weights,
                                        selected_experts=indices,hidden_states=x)
    loss=(out.float()*probe.float()).sum()
    grads=torch.autograd.grad(loss,(x,weights),create_graph=True)
    dot=(grads[0].float()*dx.float()).sum()+(grads[1].float()*dg.float()).sum()
    hvp=torch.autograd.grad(dot,(x,weights))
    return (out.detach(),)+tuple(v.detach() for v in grads+hvp)


class StableGroupTests(unittest.TestCase):
    def test_value_vjp_hvp_match_original_fixed_route(self):
        for dtype in (torch.bfloat16,torch.float32):
            for seed in (21,71):
                with self.subTest(dtype=dtype,seed=seed):
                    items=setup(dtype,seed)
                    expected=evaluate('original',*items)
                    actual=evaluate('grouped',*items)
                    for got,want in zip(actual,expected):
                        torch.testing.assert_close(got,want,rtol=0,atol=0)

    def test_unselected_nan_expert_not_touched(self):
        experts,x,indices,weights,probe,dx,dg=setup(torch.float32,81)
        # Remap all route IDs below 7 while preserving top-k uniqueness.
        indices=torch.topk(torch.randn((x.shape[0],7),generator=torch.Generator().manual_seed(22)),4,dim=-1).indices
        experts.gate_proj[7,0,0]=float('nan')
        expected=evaluate('original',experts,x,indices,weights,probe,dx,dg)
        actual=evaluate('grouped',experts,x,indices,weights,probe,dx,dg)
        for got,want in zip(actual,expected):
            self.assertTrue(torch.isfinite(got).all())
            torch.testing.assert_close(got,want,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
