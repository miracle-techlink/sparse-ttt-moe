"""Instrumentation for a *separate* LingBot reference trace; not timing code.

Wraps the eager MoE forward and replaces the TTT read with its identical
PyTorch decomposition plus NVTX markers. This perturbs scheduling and must
not be used as uninstrumented latency. install() is for an isolated process.
"""
import torch
from torch.cuda import nvtx
import sparse_ttt.integrations.lingbot_e2e_reference as ref


def install(moe):
    block_forward=moe.Qwen2TokenMoeBlock.forward
    experts_forward=moe.Qwen2FusedExperts.forward
    def block_trace(self,*args,**kwargs):
        # The sidecar checks this literal to ensure route-export is installed.
        route_export_marker='_ttt_export_route'
        with nvtx.range('moe_block_forward'):
            return block_forward(self,*args,**kwargs)
    def experts_trace(self,*args,**kwargs):
        with nvtx.range('moe_eager_expert_loop'):
            return experts_forward(self,*args,**kwargs)
    moe.Qwen2TokenMoeBlock.forward=block_trace
    moe.Qwen2FusedExperts.forward=experts_trace
    def read_trace(query,indices,gates,w1,w2):
        batch=query.shape[0]
        rows=torch.arange(batch,device=query.device)[:,None,None]
        with nvtx.range('ttt_bank_gather'):
            a,b=w1[rows,indices.long()],w2[rows,indices.long()]
        q=query.to(w1.dtype)
        with nvtx.range('ttt_first_matmul_tanh'):
            hidden=torch.tanh(torch.einsum('btd,btkdh->btkh',q,a))
        with nvtx.range('ttt_second_matmul_combine'):
            output=torch.einsum('btkh,btkhd->btkd',hidden,b)
            return (output*gates.to(output.dtype).unsqueeze(-1)).sum(dim=2)
    ref.token_routed_read=read_trace
