#!/usr/bin/env python3
"""Compare synthetic LingBot native fused MoE with route-bucketed candidate.

Two fixed seeds, one block, frozen checkpoint-shaped random weights. Explicitly
compares the native fused forward/first VJP and, where native double backward
is unsupported, candidate HVP to the independent eager reference. This is not
full model equivalence, robot data, training or a performance measurement.
"""
import argparse
import json
from pathlib import Path
import torch
from grouped_moe_a100_candidate import grouped_moe
from verify_grouped_moe_a100 import reference,metrics


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('requires an A100')
    torch.set_num_threads(2)
    E,T,D,H,K=32,51,768,512,4
    results=[]
    for seed in (971,1729):
        torch.manual_seed(seed)
        experts=moe.Qwen2FusedExperts(E,D,H).to(device='cuda',dtype=torch.bfloat16)
        for p in experts.parameters(): p.requires_grad_(False)
        x0=(torch.randn(T,D,device='cuda')*.5).bfloat16()
        logits=torch.randn(T,E,device='cuda');score=logits.softmax(dim=-1)
        route=score.topk(K,dim=-1).indices;g0=score.gather(1,route)
        g0=(g0/g0.sum(dim=-1,keepdim=True)).bfloat16()
        probe=(torch.randn(T,D,device='cuda')*.2).bfloat16()
        directions=(torch.randn_like(x0),torch.randn_like(g0))
        def run(mode):
            x=x0.detach().clone().requires_grad_();g=g0.detach().clone().requires_grad_()
            if mode=='native_fused':
                y=experts(module=None,num_experts=E,routing_weights=g,
                          selected_experts=route,hidden_states=x)
            else:
                fn=reference if mode=='eager_reference' else grouped_moe
                y=fn(x,route,g,experts.gate_proj,experts.up_proj,experts.down_proj)
            grad=torch.autograd.grad((y.float()*probe.float()).sum(),(x,g),create_graph=True,retain_graph=True)
            try:
                if not all(z.requires_grad for z in grad):
                    raise RuntimeError('first gradients do not retain a differentiable graph')
                obj=sum((u.float()*v.float()).sum() for u,v in zip(grad,directions))
                hvp=torch.autograd.grad(obj,(x,g),allow_unused=False)
                second={'supported':True,'values':tuple(z.detach() for z in hvp)}
            except Exception as exc:
                second={'supported':False,'error':f'{type(exc).__name__}: {exc}'}
            return y.detach(),tuple(z.detach() for z in grad),second
        native=run('native_fused');eager=run('eager_reference');grouped=run('grouped')
        torch.cuda.synchronize()
        item={'seed':seed,
              'grouped_vs_fused_forward':metrics(grouped[0],native[0]),
              'grouped_vs_fused_hidden_vjp':metrics(grouped[1][0],native[1][0]),
              'grouped_vs_fused_gate_vjp':metrics(grouped[1][1],native[1][1]),
              'grouped_vs_eager_forward':metrics(grouped[0],eager[0]),
              'grouped_vs_eager_hidden_vjp':metrics(grouped[1][0],eager[1][0]),
              'grouped_vs_eager_gate_vjp':metrics(grouped[1][1],eager[1][1]),
              'native_fused_hvp_supported':native[2]['supported'],
              'native_fused_hvp_error':native[2].get('error'),
              'grouped_hvp_supported':grouped[2]['supported'],
              'eager_hvp_supported':eager[2]['supported']}
        if grouped[2]['supported'] and eager[2]['supported']:
            item['grouped_vs_eager_hidden_hvp']=metrics(grouped[2]['values'][0],eager[2]['values'][0])
            item['grouped_vs_eager_gate_hvp']=metrics(grouped[2]['values'][1],eager[2]['values'][1])
        results.append(item)
        print('seed',seed, json.dumps(item),flush=True)
    result={'status':'ok','gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
            'shape':{'experts':E,'tokens':T,'d':D,'h':H,'topk':K,'dtype':'bfloat16'},
            'scope':'single MoE synthetic fixed routing and frozen expert weights; no robot or training',
            'limitations':['one random VJP/HVP direction per seed',
                           'BF16 backward is autograd rounding surrogate, not finite-difference derivative',
                           'native fused first gradient does not retain a usable graph in this environment',
                           'no claim of full LingBot equivalence'], 'results':results}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
