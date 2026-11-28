#!/usr/bin/env python3
"""A100 AB/BA and fixed-route numerical test of stable grouped MoE routing.

Single synthetic LingBot-shaped block only; this is not end-to-end timing.
Optional profiler mode captures exactly one warmed forward of one candidate,
and all profiler output must remain separate from no-profiler latency.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch

from benchmark_lingbot_e2e_reference import use_eager_fused_reference
from moe_grouped_routes_candidate import grouped_routes_forward


def summarise(v):
    s=sorted(v); k=.95*(len(s)-1); i=int(k); j=min(i+1,len(s)-1)
    return {'n':len(v),'p50_ms':statistics.median(v),'p95_ms':s[i]+(s[j]-s[i])*(k-i),'samples_ms':v}


def metrics(x,y):
    x=x.detach();y=y.detach();d=x.float()-y.float()
    return {'bitwise_equal':torch.equal(x,y),'max_abs':d.abs().max().item(),
            'relative_l2':d.norm().item()/max(y.float().norm().item(),1e-30),
            'finite':bool(torch.isfinite(x).all())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True);p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--repeat',type=int,default=20);p.add_argument('--seed',type=int,default=971)
    p.add_argument('--trace-mode',choices=['original','grouped'])
    a=p.parse_args()
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(): raise RuntimeError('A100 CUDA required')
    if a.warmup<1 or a.repeat<2:raise ValueError('need warmup >=1, repeat >=2')
    torch.set_num_threads(2); torch.manual_seed(a.seed)
    E,T,D,H,K=32,51,768,512,4
    experts=moe.Qwen2FusedExperts(E,D,H).to(device='cuda',dtype=torch.bfloat16)
    for x in experts.parameters():x.requires_grad_(False)
    x=(.5*torch.randn(T,D,device='cuda')).bfloat16()
    logits=torch.randn(T,E,device='cuda');scores=logits.softmax(-1)
    ids=scores.topk(K,dim=-1).indices
    weights=scores.gather(1,ids);weights=(weights/weights.sum(-1,keepdim=True)).bfloat16()
    probe=(.2*torch.randn(T,D,device='cuda')).bfloat16()
    directions=(torch.randn_like(x),torch.randn_like(weights))
    use_eager_fused_reference(moe)
    def original(x0,g0):
        return experts.forward(module=None,num_experts=E,routing_weights=g0,selected_experts=ids,hidden_states=x0)
    def grouped(x0,g0):
        return grouped_routes_forward(experts,routing_weights=g0,selected_experts=ids,hidden_states=x0)
    methods={'original':original,'grouped':grouped}
    def compute(fn,mode):
        if mode=='forward':
            with torch.no_grad():return fn(x,weights)
        xv=x.detach().requires_grad_();gv=weights.detach().requires_grad_()
        out=fn(xv,gv);loss=(out.float()*probe.float()).sum()
        grad=torch.autograd.grad(loss,(xv,gv),create_graph=(mode=='hvp'))
        if mode=='vjp':return out,grad
        dot=sum((r.float()*v.float()).sum() for r,v in zip(grad,directions))
        hvp=torch.autograd.grad(dot,(xv,gv))
        return out,grad,hvp
    def sync(fn):
        torch.cuda.synchronize();start=time.perf_counter();value=fn();torch.cuda.synchronize()
        return value,(time.perf_counter()-start)*1000
    if a.trace_mode:
        for _ in range(a.warmup):compute(methods[a.trace_mode],'forward')
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range('single_moe_'+a.trace_mode):compute(methods[a.trace_mode],'forward')
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
        Path(a.output).write_text(json.dumps({'status':'captured','mode':a.trace_mode,'not_a_latency_measurement':True})+'\n')
        return
    numerical={}
    for mode in ('forward','vjp','hvp'):
        actual=compute(grouped,mode);ref=compute(original,mode)
        if mode=='forward':numerical[mode]=metrics(actual,ref)
        else:
            v={'output':metrics(actual[0],ref[0]),'hidden_vjp':metrics(actual[1][0],ref[1][0]),
               'gate_vjp':metrics(actual[1][1],ref[1][1])}
            if mode=='hvp':v.update(hidden_hvp=metrics(actual[2][0],ref[2][0]),gate_hvp=metrics(actual[2][1],ref[2][1]))
            numerical[mode]=v
        del actual,ref
    # A/A controls distinguish candidate changes from nondeterministic CUDA
    # accumulation, particularly in higher-order derivatives.
    hvp_aa={}
    for name,fn in methods.items():
        first=compute(fn,'hvp');second=compute(fn,'hvp')
        hvp_aa[name]={'output':metrics(second[0],first[0]),
                      'hidden_vjp':metrics(second[1][0],first[1][0]),
                      'gate_vjp':metrics(second[1][1],first[1][1]),
                      'hidden_hvp':metrics(second[2][0],first[2][0]),
                      'gate_hvp':metrics(second[2][1],first[2][1])}
        del first,second
    timings={};memory={}
    for mode in ('forward','vjp','hvp'):
        for fn in methods.values():
            for _ in range(a.warmup):compute(fn,mode)
        raw={name:[] for name in methods}
        for i in range(a.repeat):
            order=('original','grouped') if i%2==0 else ('grouped','original')
            for name in order:
                _,ms=sync(lambda:compute(methods[name],mode));raw[name].append(ms)
        timings[mode]={name:summarise(v) for name,v in raw.items()}
        memory[mode]={}
        for name,fn in methods.items():
            torch.cuda.synchronize();base=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
            value=compute(fn,mode);torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()
            memory[mode][name]={'baseline_bytes':base,'peak_bytes':peak,'peak_delta_bytes':peak-base}
            del value
    result={'status':'completed','gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
            'shape':dict(experts=E,tokens=T,hidden=D,intermediate=H,topk=K,dtype='bfloat16'),
            'seed':a.seed,'warmup_per_mode':a.warmup,'timing':timings,'memory':memory,'numerical':numerical,'hvp_same_method_aa':hvp_aa,
            'limitations':['single synthetic block and frozen experts; no model or task-quality conclusion',
            'grouped transfers 32 expert counts to CPU once; sorting/allocator may add synchronizations',
            'BF16 cast derivative is PyTorch autograd surrogate; not derivative of rounding',
            'top-k routes have distinct valid experts; no validation cost is included',
            'GPU process sampling may miss short interference; check recorded monitor']}
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':main()
