"""Targeted finite-weight/query-mask tests for the all-expert prototype."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

SCRIPT=Path(__file__).resolve().parents[1]/'benchmarks'/'moe_all_experts_candidate.py'
SPEC=importlib.util.spec_from_file_location('moe_all_experts_candidate_for_test',SCRIPT)
MODULE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def problem():
    # Experts 0 and 1 have small finite weights. Experts 2 and 3 have large
    # finite weights, so applying them to the large first query before masking
    # would overflow even though the selected experts are completely finite.
    gate=torch.full((4,2,2),1e20,dtype=torch.bfloat16)
    up=gate.clone()
    gate[:2].fill_(1e-20);up[:2].fill_(1e-20)
    down=torch.ones((4,2,2),dtype=torch.bfloat16)
    experts=SimpleNamespace(gate_proj=gate,up_proj=up,down_proj=down)
    x=torch.tensor([[1e20,1e20],[0.1,0.2]],dtype=torch.bfloat16)
    indices=torch.tensor([[0,1],[0,1]],dtype=torch.long)
    weights=torch.full((2,2),0.5,dtype=torch.bfloat16)
    return experts,x,indices,weights


def routed_reference(experts,x,indices,weights):
    per_token=[]
    for i in range(x.shape[0]):
        slots=[]
        for j in range(indices.shape[1]):
            k=int(indices[i,j]); q=x[i:i+1]
            hidden=F.silu(F.linear(q,experts.gate_proj[k]))*F.linear(q,experts.up_proj[k])
            slots.append(F.linear(hidden*weights[i,j],experts.down_proj[k]).squeeze(0))
        per_token.append(torch.stack(slots).float().sum(0).to(x.dtype))
    return torch.stack(per_token)


class AllExpertSafetyTests(unittest.TestCase):
    def test_extreme_query_is_masked_before_unselected_experts(self):
        experts,x,indices,gates=problem()
        actual=MODULE.all_experts_forward(experts,routing_weights=gates,
                    selected_experts=indices,hidden_states=x)
        expected=routed_reference(experts,x,indices,gates)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_dormant_nonfinite_expert_is_rejected_by_default(self):
        experts,x,indices,gates=problem()
        experts.gate_proj[3,0,0]=float('nan')
        with self.assertRaisesRegex(ValueError,'finite'):
            MODULE.all_experts_forward(experts,routing_weights=gates,
                selected_experts=indices,hidden_states=x)

    def test_nan_query_does_not_poison_other_token_forward_or_gradient(self):
        experts,x,indices,gates=problem()
        x[0,0]=float('nan'); x.requires_grad_()
        actual=MODULE.all_experts_forward(experts,routing_weights=gates,
                    selected_experts=indices,hidden_states=x)
        expected=routed_reference(experts,x,indices,gates)
        torch.testing.assert_close(actual[1],expected[1],atol=0,rtol=0)
        gradient,=torch.autograd.grad(actual[1].float().sum(),x)
        self.assertTrue(torch.isfinite(gradient[1]).all())


if __name__=='__main__':unittest.main()
