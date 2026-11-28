#!/usr/bin/env python3
"""Probe torch._grouped_mm MoE compatibility and gradients on A100.

Separate research microtest; no LingBot checkpoint, training or robot input.
Uses fixed synthetic routes and finite data; tests unselected NaN expert too.
The FP32 mode is explicitly probed rather than silently cast to BF16. A
reported unsupported or numerical mismatch is not a passing implementation.
"""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from grouped_moe_a100_candidate import grouped_moe


def reference(x,ids,gates,gw,uw,dw):
    t,d=x.shape
    out=torch.zeros((t,d),device=x.device,dtype=torch.float32)
    for expert in range(gw.shape[0]):
        positions=(ids==expert).nonzero(as_tuple=False)
        if positions.numel()==0: continue
        rows,slots=positions.unbind(1)
        xx=x.index_select(0,rows)
        hidden=F.silu(F.linear(xx,gw[expert]))*F.linear(xx,uw[expert])
        hidden=hidden*gates[rows,slots,None].to(hidden.dtype)
        result=F.linear(hidden,dw[expert])
        out=out.index_add(0,rows,result.float())
    return out.to(x.dtype)


def metrics(a,b):
    x=a.float(); y=b.float(); delta=x-y
    return {'max_abs':float(delta.abs().max().item()),
            'relative_l2':float((delta.norm()/y.norm().clamp_min(1e-30)).item()),
            'finite':bool(torch.isfinite(x).all() and torch.isfinite(y).all())}


def probe(dtype,device):
    # Last expert is intentionally never selected; this tests empty offsets.
    torch.manual_seed(7)
    e,t,k,d,h=4,32,2,64,128
    scores=torch.randn(t,e-1,device=device)
    ids=scores.topk(k,dim=-1).indices
    weights=torch.softmax(scores.gather(1,ids),-1).to(dtype).detach().requires_grad_()
    x=(torch.randn(t,d,device=device,dtype=dtype)*.1).requires_grad_()
    gw=(torch.randn(e,h,d,device=device,dtype=dtype)*.08).requires_grad_()
    uw=(torch.randn(e,h,d,device=device,dtype=dtype)*.08).requires_grad_()
    dw=(torch.randn(e,d,h,device=device,dtype=dtype)*.08).requires_grad_()
    values=(x,weights,gw,uw,dw)
    result={'dtype':str(dtype),'shape':{'experts':e,'tokens':t,'topk':k,'d':d,'h':h}}
    try:
        reference_out=reference(x,ids,weights,gw,uw,dw)
        out=grouped_moe(x,ids,weights,gw,uw,dw)
        torch.cuda.synchronize()
        result['forward']=metrics(out,reference_out)
        result['forward']['candidate_l2_norm']=float(out.float().norm().item())
    except Exception as exc:
        result.update(stage='forward',supported=False,error=f'{type(exc).__name__}: {exc}')
        return result
    result['supported']=True
    tangent=torch.randn_like(out)
    try:
        g=torch.autograd.grad((out*tangent).float().sum(),values,create_graph=True)
        refg=torch.autograd.grad((reference_out*tangent).float().sum(),values,create_graph=True)
        result['vjp']=[metrics(a,b) for a,b in zip(g,refg)]
        result['vjp_norms']=[float(a.float().norm().item()) for a in g]
    except Exception as exc:
        result.update(stage='vjp',gradient_supported=False,error=f'{type(exc).__name__}: {exc}')
        return result
    result['gradient_supported']=True
    try:
        directions=[torch.randn_like(x) for x in g]
        h1=torch.autograd.grad(sum((v.float()*d.float()).sum() for v,d in zip(g,directions)),values)
        h2=torch.autograd.grad(sum((v.float()*d.float()).sum() for v,d in zip(refg,directions)),values)
        result['hvp']=[metrics(a,b) for a,b in zip(h1,h2)]
        result['hvp_norms']=[float(a.float().norm().item()) for a in h1]
        result['double_backward_supported']=True
    except Exception as exc:
        result.update(stage='hvp',double_backward_supported=False,error=f'{type(exc).__name__}: {exc}')
    try:
        bad=[w.detach().clone() for w in (gw,uw,dw)]
        for z in bad: z[-1]=float('nan')
        out_nan=grouped_moe(x.detach(),ids,weights.detach(),*bad)
        torch.cuda.synchronize()
        result['unselected_nan_expert_forward_finite']=bool(torch.isfinite(out_nan).all())
    except Exception as exc:
        result['unselected_nan_test_error']=f'{type(exc).__name__}: {exc}'
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('probe requires an actual A100')
    torch.backends.cuda.matmul.allow_tf32=False
    result={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
            'python':sys.version.split()[0],
            'scope':'single synthetic small MoE; not full LingBot or robot; no training',
            'bf16':probe(torch.bfloat16,'cuda'),'fp32':probe(torch.float32,'cuda')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
