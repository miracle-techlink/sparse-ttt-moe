#!/usr/bin/env python3
"""Time one explicit synthetic physical-feedback event; NOT full VLA latency.

Measures PyTorch safety checks + per-token selected-state gather + analytic
update + aggregation across independent session/layer states. No training,
vision or model action sampling. The tensors are synthetic latent targets,
not sensor feedback. One event is applied to each selected layer serially.
"""
import argparse,json,statistics,time,torch
from sparse_ttt.integrations.lingbot_vla2 import FastBank, physical_feedback

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layers',type=int,default=9);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--tokens',type=int,default=51);p.add_argument('--experts',type=int,default=32)
    p.add_argument('--topk',type=int,default=4);p.add_argument('--width',type=int,default=128)
    p.add_argument('--hidden',type=int,default=256);p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeat',type=int,default=10);p.add_argument('--output')
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.manual_seed(123);B,T,E,K,D,H=a.batch,a.tokens,a.experts,a.topk,a.width,a.hidden
    dev='cuda';bank=[FastBank(torch.randn(B,E,D,H,device=dev)*.02,torch.randn(B,E,H,D,device=dev)*.02) for _ in range(a.layers)]
    q=torch.randn(B,T,D,device=dev)*.1; target=q*.2+.01
    ids=torch.rand(B,T,E,device=dev).topk(K,dim=-1).indices; gates=torch.rand(B,T,K,device=dev)
    valid=torch.ones(B,T,device=dev,dtype=torch.bool)
    original=bank[0].w1.clone(); samples=[]
    for step in range(a.warmup+a.repeat):
        torch.cuda.synchronize(); start=time.perf_counter()
        for state in bank:physical_feedback(state,q,ids,gates,target,valid,lr=.01,event_id=step)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
        if step>=a.warmup:samples.append(elapsed)
    diff=(bank[0].w1-original).abs().max().item()
    result={'mode':'standalone synthetic PyTorch feedback; NOT model sampling','configuration':vars(a),
            'state_change_max_abs':diff,'samples_ms':samples,'p50_ms':statistics.median(samples),
            'note':'serial across layers, includes host safety checks and GPU synchronization; no actual sensor data'}
    text=json.dumps(result,indent=2)
    if a.output:open(a.output,'w').write(text+'\n')
    print(text)
if __name__=='__main__':main()
