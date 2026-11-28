#!/usr/bin/env python3
"""Numerically compare a single synthetic LingBot fused MoE block to eager.

No model checkpoint, physical data, training or benchmark timing. The selected
routes/weights, hidden input, probe and expert tensors are identical. CUDA
BF16 rounding and reduction order mean closeness is descriptive, not proof of
whole-LingBot equivalence. A separate second-derivative probe checks whether
fused output gradients have a valid Hessian-vector path, not just a first VJP.
"""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F

from benchmark_lingbot_e2e_reference import use_eager_fused_reference


def metrics(actual, ref):
    actual=actual.detach().float(); ref=ref.detach().float()
    delta=actual-ref
    return dict(max_abs=float(delta.abs().max().item()),
                mean_abs=float(delta.abs().mean().item()),
                relative_l2=float(delta.norm().item()/max(ref.norm().item(),1e-30)),
                ref_l2=float(ref.norm().item()),
                finite=bool(torch.isfinite(actual).all()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--seeds',default='971,1729')
    args=parser.parse_args()
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('requires an A100 CUDA device')
    torch.set_num_threads(2)
    # Matches the target LingBot action-MoE token shape and checkpoint config.
    E,T,D,H,K=32,51,768,512,4
    original=moe.Qwen2FusedExperts.forward
    use_eager_fused_reference(moe)
    results=[]
    for seed in map(int,args.seeds.split(',')):
        torch.manual_seed(seed)
        experts=moe.Qwen2FusedExperts(E,D,H).to(device='cuda',dtype=torch.bfloat16)
        for p in experts.parameters(): p.requires_grad_(False)
        x0=(torch.randn(T,D,device='cuda')*.5).bfloat16()
        logits=torch.randn(T,E,device='cuda')
        score=logits.softmax(dim=-1); route=score.topk(K,dim=-1).indices
        gates0=score.gather(1,route); gates0=(gates0/gates0.sum(dim=-1,keepdim=True)).bfloat16()
        probe=(torch.randn(T,D,device='cuda')*.2).bfloat16()
        directions=(torch.randn_like(x0),torch.randn_like(gates0))
        def run(fn):
            x=x0.detach().clone().requires_grad_()
            gates=gates0.detach().clone().requires_grad_()
            out=fn(experts,module=None,num_experts=E,routing_weights=gates,
                   selected_experts=route,hidden_states=x)
            objective=(out.float()*probe.float()).sum()
            grads=torch.autograd.grad(objective,(x,gates),create_graph=True,retain_graph=True)
            second=dict(supported=False,error=None)
            try:
                if not any(g.requires_grad for g in grads):
                    raise RuntimeError('neither first gradient retains a differentiable graph')
                dot=sum((g.float()*v.float()).sum() for g,v in zip(grads,directions))
                hvp=torch.autograd.grad(dot,(x,gates),allow_unused=True)
                if any(h is None for h in hvp):
                    raise RuntimeError('second derivative missing for at least one input')
                second=dict(supported=True, hvp=hvp)
            except Exception as exc:
                second=dict(supported=False,error=f'{type(exc).__name__}: {exc}')
            return out.detach(),tuple(g.detach() for g in grads),second
        native_out,native_grad,native_hvp=run(original)
        eager_out,eager_grad,eager_hvp=run(moe.Qwen2FusedExperts.forward)
        hvp_compare=None
        if native_hvp['supported'] and eager_hvp['supported']:
            hvp_compare=[metrics(x,y) for x,y in zip(native_hvp['hvp'],eager_hvp['hvp'])]
        results.append(dict(seed=seed,forward=metrics(eager_out,native_out),
            hidden_gradient=metrics(eager_grad[0],native_grad[0]),
            gate_gradient=metrics(eager_grad[1],native_grad[1]),
            fused_second_derivative_available=native_hvp['supported'],
            fused_second_derivative_error=native_hvp.get('error'),
            eager_second_derivative_available=eager_hvp['supported'],
            eager_second_derivative_error=eager_hvp.get('error'),
            eager_second_derivative_norms=([float(x.float().norm().item()) for x in eager_hvp['hvp']]
                                           if eager_hvp['supported'] else None),
            fused_vs_eager_second_derivative=hvp_compare))
        print(f'seed={seed} result={results[-1]}',flush=True)
    result=dict(status='completed',device=torch.cuda.get_device_name(),torch=torch.__version__,
        shape=dict(experts=E,tokens=T,hidden=D,intermediate=H,topk=K,dtype='bfloat16'),
        source='isolated LingBot checkpoint architecture; random synthetic weights and values',
        limits=['single MoE, random values and fixed route; no full-model equivalence',
                'fused and eager CUDA BF16 gemm/reduction ordering may differ',
                'first derivative is a surrogate through BF16 casts',
                'second derivative probe uses one random direction per seed and does not prove all HVPs'],
        results=results)
    path=Path(args.output); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
