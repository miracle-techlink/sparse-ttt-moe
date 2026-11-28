#!/usr/bin/env python3
"""Interleaved local-feedback microbenchmark; not LingBot E2E or training."""
import argparse,json,statistics,time,torch
from sparse_ttt.backends.tilelang.token_feedback_candidate import physical_feedback_tilelang
from sparse_ttt.integrations.lingbot_vla2 import FastBank,physical_feedback


def quantile(x,q):
    x=sorted(x);p=(len(x)-1)*q;i=int(p);j=min(i+1,len(x)-1)
    return x[i]+(x[j]-x[i])*(p-i)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeat',type=int,default=20)
    a=p.parse_args()
    if min(a.warmup,a.repeat)<1:p.error('positive warmup/repeat required')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.manual_seed(77);B,T,E,K,D,H=1,51,32,4,128,256
    w1=torch.randn(B,E,D,H,device='cuda')*.04;w2=torch.randn(B,E,H,D,device='cuda')*.04
    q=torch.randn(B,T,D,device='cuda')*.5;target=torch.randn(B,T,D,device='cuda')*.5
    ids=torch.rand(B,T,E,device='cuda').topk(K,dim=-1).indices
    gates=torch.rand(B,T,K,device='cuda');valid=torch.ones(B,T,dtype=torch.bool,device='cuda')
    funcs={'pytorch':physical_feedback,'tilelang_candidate':physical_feedback_tilelang}
    def run(name):
        bank=FastBank(w1.clone(),w2.clone());torch.cuda.synchronize();start=time.perf_counter()
        funcs[name](bank,q,ids,gates,target,valid,lr=.01,event_id=0)
        torch.cuda.synchronize();return bank,(time.perf_counter()-start)*1000
    with torch.no_grad():
        ref,_=run('pytorch');cand,_=run('tilelang_candidate')
        difference=[]
        for a0,b0 in ((ref.w1,cand.w1),(ref.w2,cand.w2)):
            delta=(a0-b0).abs();difference.append({'max_abs':delta.max().item(),'allclose':bool(torch.allclose(a0,b0,atol=1e-6,rtol=2e-5))})
        if not all(x['allclose'] for x in difference):raise RuntimeError('feedback states do not match reference')
        for i in range(a.warmup):
            for n in (('pytorch','tilelang_candidate') if i%2==0 else ('tilelang_candidate','pytorch')):run(n)
        samples={n:[] for n in funcs}
        for i in range(a.repeat):
            for n in (('pytorch','tilelang_candidate') if i%2==0 else ('tilelang_candidate','pytorch')):
                _,ms=run(n);samples[n].append(ms)
    result={'status':'ok','device':torch.cuda.get_device_name(),'shape':{'B':B,'T':T,'E':E,'K':K,'D':D,'H':H},
      'warmup':a.warmup,'repeat':a.repeat,'order':'AB/BA alternating in same process','precision':'FP32 local loss and state',
      'state_comparison':difference,
      'latency_ms':{n:{'p50':statistics.median(v),'p95':quantile(v,.95),'samples':v} for n,v in samples.items()},
      'limitations':['synthetic single-layer local feedback; not a LingBot rollout or real robot',
                     'both strict validation and final sync are included; bank cloning occurs outside timing',
                     'candidate is inference only and lacks full model/outer/meta gradients',
                     'one shape, valid-only route, FP32; results may vary by configuration']}
    with open(a.output,'w') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
