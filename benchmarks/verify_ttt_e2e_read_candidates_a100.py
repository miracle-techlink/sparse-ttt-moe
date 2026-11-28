#!/usr/bin/env python3
"""Compare differentiable routed-read candidates on A100; no model training.

Reports numerical output, VJP and HVP against the same functional FP32 gather
reference, plus alternating-order synchronized forward/backward/HVP timings
and PyTorch allocated-memory peaks. These are isolated microbenchmarks, not
LingBot model or robot control latency. CUDA_VISIBLE_DEVICES chooses the card.
"""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
from sparse_ttt.integrations.lingbot_e2e_reference import token_routed_read
from sparse_ttt.integrations.ttt_e2e_read_candidates import (
    token_routed_read_checkpointed, token_routed_read_dense,
)


def stats(samples):
    values=sorted(samples)
    idx=.95*(len(values)-1); lo=int(idx); hi=min(lo+1,len(values)-1)
    return {'n':len(values),'p50_ms':statistics.median(values),
            'p95_ms':values[lo]+(idx-lo)*(values[hi]-values[lo]),'samples_ms':samples}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--repeat',type=int,default=8)
    a=p.parse_args()
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('this benchmark requires one visible A100')
    if a.warmup<1 or a.repeat<1:
        raise ValueError('warmup and repeat must be positive')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(117)
    B,T,E,K,D,H=1,51,32,4,128,256
    q=torch.randn(B,T,D,device='cuda',dtype=torch.float32,requires_grad=True)
    ids=torch.randn(B,T,E,device='cuda').topk(K,dim=-1).indices
    gates=torch.randn(B,T,K,device='cuda',dtype=torch.float32,requires_grad=True)
    w1=(.02*torch.randn(B,E,D,H,device='cuda')).requires_grad_()
    w2=(.02*torch.randn(B,E,H,D,device='cuda')).requires_grad_()
    params=(q,gates,w1,w2)
    probe=torch.randn(B,T,D,device='cuda')
    dirs=tuple(torch.randn_like(x) for x in params)
    funcs={'gather':token_routed_read,
           'checkpointed_8':lambda q,idx,g,a,b:token_routed_read_checkpointed(q,idx,g,a,b,chunk=8),
           'dense_bmm':token_routed_read_dense}

    def tensors(fn, mode):
        out=fn(q,ids,gates,w1,w2)
        if mode=='forward':
            return (out,)
        grad=torch.autograd.grad((out*probe).sum(),params,create_graph=(mode=='hvp'))
        if mode=='forward_backward':
            return (out,*grad)
        hvp=torch.autograd.grad(grad,params,grad_outputs=dirs)
        return (out,*grad,*hvp)

    # Save detached values for exact same inputs, weights, gates and probes.
    ref=tuple(x.detach().clone() for x in tensors(funcs['gather'],'hvp'))
    names=['output','vjp_q','vjp_gates','vjp_w1','vjp_w2',
           'hvp_q','hvp_gates','hvp_w1','hvp_w2']
    compare={}
    for name in ('checkpointed_8','dense_bmm'):
        vals=tensors(funcs[name],'hvp')
        details={}
        for label,x,y in zip(names,vals,ref):
            delta=(x-y).detach()
            maxabs=delta.abs().max().item()
            rell2=delta.norm().item()/max(y.norm().item(),1e-12)
            ok=bool(torch.allclose(x,y,atol=2e-5,rtol=2e-3) and rell2<=2e-3)
            details[label]={'max_abs':maxabs,'relative_l2':rell2,'pass':ok}
        compare[name]={'pass':all(x['pass'] for x in details.values()),'details':details}
        del vals,x,y,delta
    if not all(v['pass'] for v in compare.values()):
        raise RuntimeError('candidate numerical correctness check failed: '+json.dumps(compare))
    del ref
    torch.cuda.synchronize()

    timings={name:{mode:[] for mode in ('forward','forward_backward','hvp')} for name in funcs}
    modes=('forward','forward_backward','hvp')
    for mode in modes:
        for name,fn in funcs.items():
            for _ in range(a.warmup):
                out=tensors(fn,mode); del out
        torch.cuda.synchronize()
        # Alternating mirrored order limits systematic order bias.
        for iteration in range(a.repeat):
            order=list(funcs) if iteration%2==0 else list(reversed(funcs))
            for name in order:
                torch.cuda.synchronize()
                t0=time.perf_counter(); out=tensors(funcs[name],mode); torch.cuda.synchronize()
                timings[name][mode].append((time.perf_counter()-t0)*1000)
                del out
    memory={}
    for mode in modes:
        for name,fn in funcs.items():
            gc.collect()
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out=tensors(fn,mode); torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()
            memory.setdefault(name,{})[mode]={'baseline_bytes':before,'peak_bytes':peak,
                                              'increment_bytes':peak-before}
            del out
    result={'status':'pass','gpu':torch.cuda.get_device_name(),
            'shape':{'B':B,'T':T,'E':E,'K':K,'D':D,'H':H},'dtype':'float32',
            'tf32_matmul':False,'warmup':a.warmup,'repeat_each':a.repeat,
            'order':'alternating mirrored order per mode','numerical':compare,
            'timing':{name:{mode:stats(v) for mode,v in data.items()} for name,data in timings.items()},
            'memory':memory,'limitations':['synthetic single layer, fixed top-k routes',
                'no model, sensor pipeline, optimizer, or end-to-end latency',
                'dense_bmm executes all experts despite sparse routing',
                'checkpoint recomputes during backward and may affect complete-model scheduling',
                'unmonitored brief GPU co-tenancy can affect individual samples']}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
