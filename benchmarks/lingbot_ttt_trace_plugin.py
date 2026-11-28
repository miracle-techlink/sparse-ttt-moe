"""Instrumented inference sidecar, exclusively for separate Nsight traces.

NVTX/Python ranges change Dynamo compilation and scheduling. Do not use timings
from this plugin as production latency or compare its output timing directly
against an uninstrumented baseline. Original sidecar remains unchanged.
"""
import contextlib
import torch
import torch.nn.functional as F
from sparse_ttt.integrations import lingbot_vla2 as base

@contextlib.contextmanager
def region(name):
    torch.cuda.nvtx.range_push(name)
    try: yield
    finally: torch.cuda.nvtx.range_pop()


def attach(model,args):
    handle=base.attach(model,args)
    for h in handle.handles: h.remove()
    handle.handles=[]
    blocks=[m for m in model.modules() if type(m).__name__=='Qwen2TokenMoeBlock']
    for layer in handle.layers:
        @torch._dynamo.disable
        def hook(block, inputs, output, layer=layer):
            if handle.scale==0:return output
            x=inputs[0];y,logits=output
            with region('ttt_route'):
                indices,gates=base._route(block,logits,x.shape[0],x.shape[1]);gates=gates.to(x.dtype)
            down,up=handle.proj[layer]
            with region('ttt_down_projection'):
                query=F.linear(x,down)
            with region('ttt_direct_bank_read'):
                from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
                bank=handle.banks[layer]
                if bank.w1.shape[1]!=block.num_experts: raise ValueError('expert domain mismatch')
                read=token_routed_read(query,indices,gates,bank.w1,bank.w2,trusted_route=True)
            with region('ttt_up_projection_and_add'):
                residual=F.linear(read.to(up.dtype),up).to(y.dtype)
                result=y+handle.scale*residual
            return result,logits
        handle.handles.append(blocks[layer].register_forward_hook(hook))
    return handle
