"""AB/BA same-process nine-layer synthetic feedback; not full-model E2E."""
import json
import math
import statistics
import time
from pathlib import Path
import torch
from sparse_ttt.integrations.lingbot_vla2 import FastBank, physical_feedback
from sparse_ttt.backends.tilelang.token_feedback_candidate import physical_feedback_tilelang


def percentile(xs,p):
    ys=sorted(xs);pos=(len(ys)-1)*p;lo=math.floor(pos);hi=math.ceil(pos)
    return ys[lo]+(ys[hi]-ys[lo])*(pos-lo)


def main():
    device=torch.device('cuda');gen=torch.Generator(device='cpu').manual_seed(123)
    layers=range(9);b,t,e,k,d,h=1,51,32,4,128,256
    initial={};observations={}
    for i in layers:
        w1=(torch.randn((b,e,d,h),generator=gen)*.02).to(device)
        w2=(torch.randn((b,e,h,d),generator=gen)*.02).to(device)
        q=(torch.randn((b,t,d),generator=gen)*.1).to(device)
        idx=torch.rand((b,t,e),generator=gen).topk(k,dim=-1).indices.to(device)
        gates=torch.rand((b,t,k),generator=gen).to(device)
        valid=torch.ones((b,t),dtype=torch.bool,device=device)
        initial[i]=(w1,w2);observations[i]=(q,idx,gates,q*.2+.01,valid)
    groups={name:{i:FastBank(w1.clone(),w2.clone()) for i,(w1,w2) in initial.items()}
            for name in ('torch','tilelang')}
    updates={'torch':physical_feedback,'tilelang':physical_feedback_tilelang}
    samples={name:[] for name in updates};warmup={name:[] for name in updates}
    with torch.inference_mode():
        for event in range(12):
            names=('torch','tilelang') if event%2==0 else ('tilelang','torch')
            for name in names:
                torch.cuda.synchronize();start=time.perf_counter()
                for i in layers:
                    updates[name](groups[name][i],*observations[i],lr=.01,event_id=event)
                torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                (warmup if event<2 else samples)[name].append(elapsed)
            # Compare all nine banks after every event, outside measured region.
            for i in layers:
                torch.testing.assert_close(groups['tilelang'][i].w1,groups['torch'][i].w1,rtol=2e-5,atol=1e-6)
                torch.testing.assert_close(groups['tilelang'][i].w2,groups['torch'][i].w2,rtol=2e-5,atol=1e-6)
    results={'shape':{'layers':9,'B':b,'T':t,'E':e,'K':k,'D':d,'H':h},
       'scope':'nine-layer standalone synthetic feedback only; no sampling or robot; same initialized banks, fixed events, alternating AB/BA, sequential updates',
       'warmup':warmup,'samples_ms':samples,
       'p50_ms':{n:statistics.median(xs) for n,xs in samples.items()},
       'p95_ms':{n:percentile(xs,.95) for n,xs in samples.items()},
       'max_abs_error':max((groups['tilelang'][i].w1-groups['torch'][i].w1).abs().max().item() for i in layers),
       'max_abs_error_w2':max((groups['tilelang'][i].w2-groups['torch'][i].w2).abs().max().item() for i in layers)}
    Path('results/nine-layer-feedback-ab.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
