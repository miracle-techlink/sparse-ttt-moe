"""Experimental LingBot MoE exact-route export sidecar.

Requires a custom route-export change in an isolated LingBot checkout. When
`_ttt_export_route` is enabled, the MoE must return its output, router logits,
selected expert indices and routing weights. The indices and weights come from
the MoE that actually executed; no second route selection is assumed free.
Inference only; fast-state updates and their concurrency follow the base handle.
"""
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from .lingbot_vla2 import LingBotTTTHandle, token_read

class ReuseRouteHandle(LingBotTTTHandle):
    def __init__(self, model, args):
        blocks=[m for m in model.modules() if type(m).__name__=='Qwen2TokenMoeBlock']
        layers=tuple(getattr(args,'layers',list(range(0,36,4))))
        for idx in layers:
            if not isinstance(idx,int) or not 0 <= idx < len(blocks):
                raise ValueError('invalid action MoE layer')
            forward=getattr(type(blocks[idx]),'forward',None)
            if forward is None or '_ttt_export_route' not in forward.__code__.co_consts:
                raise RuntimeError('isolated LingBot MoE requires custom route export')
            if getattr(blocks[idx],'_ttt_export_route',False):
                raise RuntimeError('MoE block is already exporting a route')
        self._export_blocks=[]
        super().__init__(model,args)
        for idx in self.layers:
            block=blocks[idx]
            had_instance_flag='_ttt_export_route' in block.__dict__
            prior=block.__dict__.get('_ttt_export_route')
            block._ttt_export_route=True
            self._export_blocks.append((block,had_instance_flag,prior))

    def _hook(self,layer):
        def fn(block,inputs,output):
            if not isinstance(output,tuple) or len(output)!=4:
                raise RuntimeError('expected exact exported LingBot route')
            y,logits,indices,gates=output
            if self.scale==0:
                return y,logits
            x=inputs[0]
            if x.ndim!=3 or x.shape[0]!=self.batch:
                raise ValueError('fixed session batch required')
            batch,tokens=x.shape[:2];k=block.top_k
            if indices.shape!=(batch*tokens,k) or gates.shape!=(batch*tokens,k):
                raise ValueError('exported token route shape mismatch')
            indices=indices.reshape(batch,tokens,k);gates=gates.reshape(batch,tokens,k)
            down,up=self.proj[layer]
            if down.dtype!=x.dtype:
                down,up=down.to(x.dtype),up.to(x.dtype);self.proj[layer]=(down,up)
            query=F.linear(x,down);bank=self.banks[layer]
            if self.backend=='tilelang_opaque':
                from sparse_ttt.backends.tilelang.token_routed_op import token_routed_read_op
                read=token_routed_read_op(query,indices,gates,bank.w1,bank.w2)
            elif self.backend=='tilelang_direct':
                if bank.w1.shape[1]!=block.num_experts or bank.w2.shape[1]!=block.num_experts:
                    raise ValueError('fast state expert domain differs from original router')
                from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
                read=token_routed_read(query,indices,gates,bank.w1,bank.w2,trusted_route=True)
            else:
                read=token_read(query,indices,gates,bank,backend=self.backend)
            if self.capture_feedback:
                self.last_observation[layer]=(query.detach().float(),indices.detach(),gates.detach())
            residual=F.linear(read.to(up.dtype),up).to(y.dtype)
            if self.track_reads:self.read_calls[layer]+=1
            return y+self.scale*residual,logits
        return fn

    def close(self):
        super().close()
        for block,had_instance_flag,prior in self._export_blocks:
            if had_instance_flag: block._ttt_export_route=prior
            else: del block._ttt_export_route
        self._export_blocks.clear()

def attach(model,args=None):
    return ReuseRouteHandle(model,args or SimpleNamespace())
