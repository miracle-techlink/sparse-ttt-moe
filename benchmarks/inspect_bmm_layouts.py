#!/usr/bin/env python3
"""Count routed BMM operand layouts in one synthetic rollout; not a timing run."""
import argparse
from collections import Counter
import json
import torch
import sparse_ttt.backends.tilelang.autograd as routed
from profile_a100 import make_work
from verify_a100 import make_input, make_model, force_stable_router


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--backend',default='tilelang_native')
    p.add_argument('--mode',choices=['online','meta'],default='meta')
    p.add_argument('--batch',type=int,default=2); p.add_argument('--experts',type=int,default=16)
    p.add_argument('--topk',type=int,default=2); p.add_argument('--width',type=int,default=128)
    p.add_argument('--hidden',type=int,default=256); p.add_argument('--sensor-dim',type=int,default=8)
    p.add_argument('--events',type=int,default=2); p.add_argument('--flow-steps',type=int,default=4)
    p.add_argument('--dtype',default='float32'); p.add_argument('--compute-dtype',default='bfloat16')
    p.add_argument('--seed',type=int,default=123); p.add_argument('--output')
    args=p.parse_args(); args.nvtx=False
    device=torch.device(args.device)
    torch.set_num_threads(1); torch.manual_seed(args.seed)
    model=make_model(args,device,getattr(torch,args.dtype),args.backend,getattr(torch,args.compute_dtype))
    force_stable_router(model)
    data=make_input(args,device,getattr(torch,args.dtype))
    original=routed._raw_bmm
    counts=Counter()
    def inspect(a,b,backend):
        for side,x in (('a',a),('b',b)):
            layout=('contiguous' if x.is_contiguous() else
                    'dense_transpose' if x.transpose(1,2).is_contiguous() else 'other')
            counts[(side,layout,str(x.dtype),tuple(x.shape),tuple(x.stride()))]+=1
        return original(a,b,backend)
    routed._raw_bmm=inspect
    try:
        make_work(model,data,args,device)()
        if device.type=='cuda': torch.cuda.synchronize(device)
    finally:
        routed._raw_bmm=original
    rows=[{'side':k[0],'layout':k[1],'dtype':k[2],'shape':k[3],'stride':k[4],
           'calls':v,'bytes_per_call':torch.empty((),dtype=getattr(torch,k[2].split('.')[-1])).element_size()*k[3][0]*k[3][1]*k[3][2]}
          for k,v in counts.most_common()]
    text=json.dumps({'config':vars(args),'operand_layouts':rows,
                     'note':'One instrumented synthetic rollout; counts are not timings. Broadcast or sliced layouts fall back to other.'},indent=2)
    if args.output:
        with open(args.output,'w') as f: f.write(text+'\n')
    print(text)
if __name__=='__main__': main()
