#!/usr/bin/env python3
"""A100 AB/BA target-shape routed grouped-MoE reference benchmark.

Single synthetic MoE, no LingBot checkpoint and no training. Both algorithms
execute eager PyTorch; the current SM80 torch._grouped_mm uses device-to-host
offset transfer and per-expert mm. No claim of a single device grouped kernel.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch

from grouped_moe_a100_candidate import grouped_moe
from verify_grouped_moe_a100 import reference,metrics


def dist(samples):
    s=sorted(samples)
    def quantile(q):
        x=(len(s)-1)*q;i=int(x);j=min(len(s)-1,i+1)
        return s[i]+(s[j]-s[i])*(x-i)
    return {'n':len(s),'p50_ms':statistics.median(s),'p95_ms':quantile(.95),
            'samples_ms':samples}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--forward-repeat',type=int,default=30)
    p.add_argument('--vjp-repeat',type=int,default=12)
    p.add_argument('--hvp-repeat',type=int,default=6)
    p.add_argument('--warmup',type=int,default=3)
    a=p.parse_args()
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('A100 required')
    if min(a.forward_repeat,a.vjp_repeat,a.hvp_repeat)<1 or a.warmup<1:
        raise ValueError('positive repeats/warmup required')
    torch.manual_seed(20261128)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda'; dtype=torch.bfloat16
    E,T,D,H,K=32,51,768,512,4
    scores=torch.randn((T,E),device=device,dtype=torch.float32)
    ids=scores.topk(K,dim=-1).indices
    raw_gates=torch.sigmoid(scores.gather(1,ids))
    gates=(raw_gates/raw_gates.sum(dim=-1,keepdim=True)).to(dtype).detach().requires_grad_()
    x=(torch.randn(T,D,device=device,dtype=dtype)*.1).requires_grad_()
    gw=(torch.randn(E,H,D,device=device,dtype=dtype)*.04).requires_grad_()
    uw=(torch.randn(E,H,D,device=device,dtype=dtype)*.04).requires_grad_()
    dw=(torch.randn(E,D,H,device=device,dtype=dtype)*.04).requires_grad_()
    values=(x,gates,gw,uw,dw)
    upstream=torch.randn((T,D),device=device,dtype=dtype)
    directions=[torch.randn_like(v) for v in values]
    def apply(f):
        return f(x,ids,gates,gw,uw,dw)
    def vjp(f, graph):
        output=apply(f)
        return output,torch.autograd.grad((output*upstream).float().sum(),values,create_graph=graph)
    def hvp(f):
        out,g=vjp(f,True)
        z=sum((aa.float()*bb.float()).sum() for aa,bb in zip(g,directions))
        return out,g,torch.autograd.grad(z,values)
    print('starting target shape forward/VJP/HVP comparison',flush=True)
    ra,rg,rh=hvp(reference)
    ca,cg,ch=hvp(grouped_moe)
    torch.cuda.synchronize()
    numeric={'forward':metrics(ca,ra),
             'vjp':{name:metrics(a,b) for name,a,b in zip(['x','gates','gate_proj','up_proj','down_proj'],cg,rg)},
             'hvp':{name:metrics(a,b) for name,a,b in zip(['x','gates','gate_proj','up_proj','down_proj'],ch,rh)},
             'forward_l2_norm':float(ra.float().norm().item()),
             'vjp_l2_norms':[float(z.float().norm().item()) for z in rg],
             'hvp_l2_norms':[float(z.float().norm().item()) for z in rh]}
    if not all(z['finite'] for z in [numeric['forward'],*numeric['vjp'].values(),*numeric['hvp'].values()]):
        raise RuntimeError('nonfinite numeric comparison')
    del ra,rg,rh,ca,cg,ch

    def timer(fn):
        torch.cuda.synchronize();t=time.perf_counter();value=fn();torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000
        del value
        return ms
    functions={'reference':reference,'grouped':grouped_moe}
    timings={}
    for mode,reps in [('forward',a.forward_repeat),('forward_vjp',a.vjp_repeat),('forward_vjp_hvp',a.hvp_repeat)]:
        def call(f):
            if mode=='forward':
                with torch.no_grad(): return apply(f)
            if mode=='forward_vjp': return vjp(f,False)
            return hvp(f)
        for _ in range(a.warmup):
            for f in functions.values(): timer(lambda:call(f))
        by_name={k:[] for k in functions};peak={}
        for k in range(reps):
            order=['reference','grouped'] if k%2==0 else ['grouped','reference']
            for name in order:
                torch.cuda.reset_peak_memory_stats()
                by_name[name].append(timer(lambda:call(functions[name])))
                peak[name]=max(peak.get(name,0),torch.cuda.max_memory_allocated())
        timings[mode]={name:{**dist(v),'peak_allocated_bytes':peak[name]} for name,v in by_name.items()}
        print(mode,'reference',timings[mode]['reference']['p50_ms'],
              'grouped',timings[mode]['grouped']['p50_ms'],flush=True)
    result={'status':'ok','gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
            'shape':{'experts':E,'tokens':T,'d':D,'h':H,'topk':K,'dtype':str(dtype)},
            'route':'fixed synthetic random top4', 'all_weights_require_grad':True,
            'warmup_per_mode':a.warmup,'numerical':numeric,'timings':timings,
            'notes':['AB/BA alternating calls within one process; CUDA synchronization in each timing',
                     'includes route sorting and device→host offsets inside grouped_mm',
                     'FP32 expert aggregation; BF16 gate multiplies before down projection',
                     'single synthetic layer; no real robot or model forward',
                     'actual SM80 implementation is per-expert mm, not GPU-native grouped GEMM',
                     'all expert weights require grad; freeze configuration may have different costs']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
