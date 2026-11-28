#!/usr/bin/env python3
"""Short isolated profiler diagnosis of grouped-mm offset transfer behavior.

Synthetic single grouped-mm forward; no timing claims or model training.
"""
import argparse
import json
from pathlib import Path
import torch
from torch.profiler import profile,ProfilerActivity


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('requires A100')
    x=torch.randn((32,64),device='cuda',dtype=torch.bfloat16)
    w=torch.randn((4,64,128),device='cuda',dtype=torch.bfloat16)
    offsets=torch.tensor([8,16,24,32],device='cuda',dtype=torch.int32)
    for _ in range(3): torch._grouped_mm(x,w,offsets)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as prof:
        torch._grouped_mm(x,w,offsets)
    torch.cuda.synchronize()
    args.output.mkdir(parents=True,exist_ok=True)
    trace=args.output/'single-grouped-mm-trace.json'
    prof.export_chrome_trace(str(trace))
    values=json.loads(trace.read_text())
    events=values.get('traceEvents',[])
    relevant=[]
    for x in events:
        name=x.get('name',''); low=name.lower()
        if any(t in low for t in ('grouped_mm','memcpy','synchronize','aten::mm')):
            relevant.append({'name':name,'cat':x.get('cat'),'dur_us':x.get('dur'), 'args':x.get('args',{})})
    summary={'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
             'scope':'one warm grouped-mm forward; separate profiler run, not E2E or latency',
             'shape':{'experts':4,'rows':32,'d':64,'h':128},'events':relevant}
    (args.output/'single-grouped-mm-summary.json').write_text(json.dumps(summary,indent=2,default=str)+'\n')
    print(json.dumps(summary,indent=2,default=str))


if __name__=='__main__': main()
