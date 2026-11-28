#!/usr/bin/env python3
"""A100 synthetic AB/BA test: eager routed MoE versus all-expert BMM.

Compares value, first VJP and second HVP with fixed true top-k routes; times
are synchronized isolated single-block wall latency, not full LingBot E2E.
Both paths use identical frozen BF16 expert weights and FP32 expert sums.
"""
import argparse
import json
import statistics
import time
from pathlib import Path
import torch

from benchmark_lingbot_e2e_reference import use_eager_fused_reference
from moe_all_experts_candidate import all_experts_forward, validate_finite_weights


def metrics(x,y):
    x=x.detach().float(); y=y.detach().float(); d=x-y
    return {'max_abs':d.abs().max().item(),'relative_l2':d.norm().item()/max(y.norm().item(),1e-30),
            'reference_l2':y.norm().item(),'finite':bool(torch.isfinite(x).all())}


def summarise(v):
    s=sorted(v); k=.95*(len(s)-1); i=int(k); j=min(i+1,len(s)-1)
    return {'n':len(v),'p50_ms':statistics.median(v),'p95_ms':s[i]+(s[j]-s[i])*(k-i),'samples_ms':v}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True); p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--repeat',type=int,default=10); p.add_argument('--seed',type=int,default=971)
    a=p.parse_args()
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('requires A100 CUDA')
    if a.warmup<0 or a.repeat<2: raise ValueError('need nonnegative warmup and at least two repetitions')
    torch.set_num_threads(2); torch.manual_seed(a.seed)
    E,T,D,H,K=32,51,768,512,4
    experts=moe.Qwen2FusedExperts(E,D,H).to(device='cuda',dtype=torch.bfloat16)
    for p0 in experts.parameters(): p0.requires_grad_(False)
    x=(.5*torch.randn(T,D,device='cuda')).bfloat16()
    logits=torch.randn(T,E,device='cuda'); scores=logits.softmax(-1)
    indices=scores.topk(K,dim=-1).indices
    gates=scores.gather(1,indices); gates=(gates/gates.sum(-1,keepdim=True)).bfloat16()
    probe=(.2*torch.randn(T,D,device='cuda')).bfloat16()
    directions=(torch.randn_like(x),torch.randn_like(gates))
    use_eager_fused_reference(moe)
    # Validating immutable weights once is outside the trusted-path timer;
    # the alternative checked path below includes the full per-call cost.
    validate_finite_weights(experts)
    def eager(x0,g0):
        return experts.forward(module=None,num_experts=E,routing_weights=g0,
                               selected_experts=indices,hidden_states=x0)
    def candidate(x0,g0):
        return all_experts_forward(experts,routing_weights=g0,
                                   selected_experts=indices,hidden_states=x0,
                                   finite_weights_validated=True)
    def checked_candidate(x0,g0):
        return all_experts_forward(experts,routing_weights=g0,
                                   selected_experts=indices,hidden_states=x0)
    methods={'routed_eager':eager,'all_experts_prevalidated':candidate,
             'all_experts_checked':checked_candidate}
    # Adversarial safety checks use the same routed semantics. Non-finite
    # weights, including dormant experts, are explicitly rejected by default.
    safety={}
    for label,bad in (('nan_query',float('nan')),('inf_query',float('inf')),('huge_query',1e38)):
        altered=x.clone();altered[0,0]=bad
        with torch.no_grad():
            ref=eager(altered,gates); out=checked_candidate(altered,gates)
        same_finite=torch.equal(torch.isfinite(out),torch.isfinite(ref))
        normal_rows=torch.isfinite(out[1:]).all().item() and torch.isfinite(ref[1:]).all().item()
        normal_error=(out[1:].float()-ref[1:].float()).abs().max().item()
        safety[label]={'matching_finite_pattern':same_finite,'other_rows_finite':bool(normal_rows),
                       'other_rows_max_abs':normal_error}
        if not same_finite or not normal_rows or normal_error>5e-4:
            raise RuntimeError('nonfinite query mask isolation check failed: '+label)
    bad_indices=scores[:,:-1].topk(K,dim=-1).indices
    before=experts.gate_proj[-1,0,0].clone()
    try:
        with torch.no_grad(): experts.gate_proj[-1,0,0]=float('nan')
        ref=experts.forward(module=None,num_experts=E,routing_weights=gates,
                            selected_experts=bad_indices,hidden_states=x)
        if not bool(torch.isfinite(ref).all()):
            raise RuntimeError('reference unexpectedly touched unselected invalid expert')
        try:
            all_experts_forward(experts,routing_weights=gates,selected_experts=bad_indices,hidden_states=x)
        except ValueError as exc:
            safety['unselected_nan_weight_rejected']=('finite' in str(exc))
        else:
            safety['unselected_nan_weight_rejected']=False
        if not safety['unselected_nan_weight_rejected']:
            raise RuntimeError('nonfinite unused expert weight must be rejected')
    finally:
        with torch.no_grad(): experts.gate_proj[-1,0,0]=before
    validate_finite_weights(experts)
    # Masking one poisoned query must not contaminate gradients of other rows.
    for label,fn in (('reference',eager),('candidate',checked_candidate)):
        x_bad=x.clone();x_bad[0,0]=float('nan');x_bad.requires_grad_()
        y=fn(x_bad,gates); grad,=torch.autograd.grad(y[1:].float().sum(),x_bad)
        safety[label+'_other_query_gradients_finite']=bool(torch.isfinite(grad[1:]).all())
        if not safety[label+'_other_query_gradients_finite']:
            raise RuntimeError('other rows gradients polluted: '+label)
    def compute(fn,mode):
        if mode=='forward':
            with torch.no_grad(): return fn(x,gates)
        x0=x.detach().requires_grad_(); g0=gates.detach().requires_grad_()
        out=fn(x0,g0); loss=(out.float()*probe.float()).sum()
        grad=torch.autograd.grad(loss,(x0,g0),create_graph=(mode=='hvp'))
        if mode=='vjp': return out,grad
        dot=sum((r.float()*v.float()).sum() for r,v in zip(grad,directions))
        hvp=torch.autograd.grad(dot,(x0,g0))
        return out,grad,hvp
    def sync_time(fn):
        torch.cuda.synchronize(); start=time.perf_counter(); out=fn(); torch.cuda.synchronize()
        return out,(time.perf_counter()-start)*1000
    numer={}
    for mode in ('forward','vjp','hvp'):
        left=compute(candidate,mode); right=compute(eager,mode)
        if mode=='forward': numer[mode]=metrics(left,right)
        else:
            numer[mode]={'output':metrics(left[0],right[0]),
                         'hidden_vjp':metrics(left[1][0],right[1][0]),
                         'gate_vjp':metrics(left[1][1],right[1][1])}
            if mode=='hvp':
                numer[mode].update(hidden_hvp=metrics(left[2][0],right[2][0]),gate_hvp=metrics(left[2][1],right[2][1]))
        del left,right
    times={}; memory={}
    for mode in ('forward','vjp','hvp'):
        for name in methods:
            for _ in range(a.warmup): compute(methods[name],mode)
        torch.cuda.synchronize()
        times[mode]={}
        # Two independent paired AB/BA comparisons: no-validation fast path
        # against routed reference, then validated versus strict each-call.
        for label,pair in (('against_routed',('routed_eager','all_experts_prevalidated')),
                           ('validation_cost',('all_experts_prevalidated','all_experts_checked'))):
            raw={name:[] for name in pair}
            for i in range(a.repeat):
                order=pair if i%2==0 else tuple(reversed(pair))
                for name in order:
                    _,ms=sync_time(lambda:compute(methods[name],mode));raw[name].append(ms)
            times[mode][label]={name:summarise(v) for name,v in raw.items()}
        memory[mode]={}
        for name,fn in methods.items():
            torch.cuda.synchronize(); baseline=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
            value=compute(fn,mode); torch.cuda.synchronize(); peak=torch.cuda.max_memory_allocated()
            memory[mode][name]={'baseline_allocated_bytes':baseline,'peak_allocated_bytes':peak,'peak_delta_bytes':peak-baseline}
            del value
    result={'status':'completed','gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
        'shape':{'experts':E,'tokens':T,'hidden':D,'intermediate':H,'topk':K,'dtype':'bfloat16'},
        'seed':a.seed,'warmup_per_mode':a.warmup,'timing':times,'memory':memory,'numerical':numer,'safety_checks':safety,
        'limitations':['random synthetic single block; frozen expert weights; not full model',
        'all-expert GEMM does ~E/K more expert multiplies and is not a sparse kernel',
        'prevalidated path excludes one-time validation and is safe only while all checked expert weights stay immutable and finite',
        'BF16 cast gradients are PyTorch autograd surrogates, not finite differences of rounding',
        'no pretrained quality or real robot validation; no network-level speed claim',
        'kernel launch/service times may overlap; separate profiler analysis required']}
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__=='__main__': main()
