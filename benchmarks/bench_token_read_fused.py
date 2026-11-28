#!/usr/bin/env python3
"""Independent interleaved inference microbench; not a LingBot E2E benchmark."""
import argparse
import json
import statistics
import time
import torch
from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
from sparse_ttt.backends.tilelang.token_routed_read_fused import token_routed_read_fused


def quantile(values,q):
    x=sorted(values); z=(len(x)-1)*q;i=int(z);j=min(i+1,len(x)-1)
    return x[i]+(x[j]-x[i])*(z-i)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeat',type=int,default=100);p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--output',required=True);a=p.parse_args()
    if a.repeat<1 or a.warmup<1: p.error('positive warmup/repeat required')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.manual_seed(405); B,T,E,K,D,H=1,51,32,4,128,256
    q=(torch.randn(B,T,D,device='cuda')*.2).to(torch.bfloat16)
    ids=torch.rand(B,T,E,device='cuda').topk(K,dim=-1).indices.contiguous()
    gates=torch.rand(B,T,K,device='cuda').to(torch.bfloat16)
    w1=torch.randn(B,E,D,H,device='cuda')*.05;w2=torch.randn(B,E,H,D,device='cuda')*.05
    ops={'three_kernel':token_routed_read,'two_kernel':token_routed_read_fused}
    def run(name):return ops[name](q,ids,gates,w1,w2,trusted_route=True)
    with torch.inference_mode():
        x=run('three_kernel');y=run('two_kernel');torch.cuda.synchronize()
        delta=(x-y).abs(); norm=torch.linalg.vector_norm(x)
        error={'max_abs':delta.max().item(),'relative_l2':(torch.linalg.vector_norm(x-y)/norm.clamp_min(1e-30)).item(),
               'allclose':bool(torch.allclose(x,y,atol=.005,rtol=.03))}
        if not error['allclose']: raise RuntimeError('numeric mismatch: '+str(error))
        for i in range(a.warmup):
            for name in (('three_kernel','two_kernel') if i%2==0 else ('two_kernel','three_kernel')):run(name)
        torch.cuda.synchronize()
        out={'three_kernel':[],'two_kernel':[]}
        for i in range(a.repeat):
            for name in (('three_kernel','two_kernel') if i%2==0 else ('two_kernel','three_kernel')):
                torch.cuda.synchronize();start=time.perf_counter();run(name);torch.cuda.synchronize()
                out[name].append((time.perf_counter()-start)*1000)
    result={'status':'ok','device':torch.cuda.get_device_name(), 'shape':{'B':B,'T':T,'E':E,'K':K,'D':D,'H':H},
            'warmup':a.warmup,'repeat':a.repeat,'order':'AB/BA alternating within a single process','error':error,
            'latency_ms':{name:{'p50':statistics.median(v),'p95':quantile(v,.95),'samples':v} for name,v in out.items()},
            'limitations':['synthetic kernel microbenchmark, no LingBot model, no training/updates',
                           'private valid top-k; trusted_route bypasses asynchronous assertion',
                           'synchronized host wall time, includes Python launch overhead and no profiling',
                           'one fixed shape and input; runtime may differ in full compiled model']}
    with open(a.output,'w') as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
