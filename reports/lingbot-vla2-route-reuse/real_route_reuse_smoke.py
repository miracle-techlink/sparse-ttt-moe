from types import SimpleNamespace
import torch
from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import Qwen2TokenMoeBlock
from sparse_ttt.integrations.lingbot_vla2 import _route

torch.manual_seed(514)
c=SimpleNamespace(num_experts=32,num_experts_per_tok=4,norm_topk_prob=True,hidden_size=8,
 moe_intermediate_size=16,shared_expert_intermediate_size=16,hidden_act='silu',
 _moe_implementation='eager',router_activation='sigmoid',routed_scaling_factor=4.0,use_shared_expert_gate=True)
m=Qwen2TokenMoeBlock(c).cuda().eval();x=torch.randn(2,51,8,device='cuda')*.1
with torch.no_grad():
    base_y,base_logits=m(x)
    m._ttt_export_route=True
    y,logits,ids,weights=m(x)
    refids,refgates=_route(m,logits,2,51)
    assert torch.equal(base_y,y) and torch.equal(base_logits,logits)
    assert torch.equal(ids,refids.reshape(-1,4)) and torch.equal(weights,refgates.reshape(-1,4).to(x.dtype))
    m.gate.weight.zero_();m.e_score_correction_bias.zero_()
    _,tlogits,tids,tgates=m(x)
    ti,tg=_route(m,tlogits,2,51)
    assert torch.equal(tids,ti.reshape(-1,4)) and torch.equal(tgates,tg.reshape(-1,4).to(x.dtype))
    del m._ttt_export_route
    assert len(m(x))==2
print('actual upstream patched MoE B=2 T=51 E=32 K=4, standard, tied logits, export flag and original output: PASS')
