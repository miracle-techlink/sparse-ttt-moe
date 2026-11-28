#!/usr/bin/env python3
"""Independent CPU-vs-A100 numeric check for the routed GDN reference.

No model weights or real robot data are loaded.  The small FP64 example checks
native physical-event updates, the linear-task-gradient ablation, and their
outer gradients against the same CPU computation.  One FP32 read uses LingBot's
target B1/T51/E32/K4/D128/H256 shape and checks the exact FP32 state footprint.
This is not a latency test or a GDN-vs-TTT quality experiment.
"""
import argparse
import json
from pathlib import Path
import torch

from sparse_ttt.integrations.gdn_e2e_reference import (
    NativeGDNEventProjector, gdn_read, gradient_state_update,
)


def metrics(a,b):
    a=a.detach().cpu().double(); b=b.detach().cpu().double()
    diff=a-b
    return dict(max_abs=diff.abs().max().item(),
                relative_l2=(diff.norm()/b.norm().clamp_min(1e-30)).item(),
                finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()))


def compare(label,cpu,gpu,out,*,atol,rtol):
    stat=metrics(gpu,cpu)
    stat['atol']=atol; stat['rtol']=rtol
    stat['pass']=stat['finite'] and bool(torch.allclose(cpu,gpu.cpu(),atol=atol,rtol=rtol))
    out[label]=stat


def native_example(device, *, seed=87):
    torch.manual_seed(seed)
    dtype=torch.float64; b,t,e,d,h,k,p=2,2,3,2,4,2,2
    # Generate every input on CPU so CPU/GPU data match bit-for-bit.
    def leaf(*shape): return torch.randn(*shape,dtype=dtype).to(device).requires_grad_()
    state=leaf(b,e,h,h);q=leaf(b,t,d);gate=leaf(b,t,k)
    inp=leaf(h,d);out=leaf(d,h)
    feedback=torch.randn(b,t,p,dtype=dtype).to(device).requires_grad_()
    mask=torch.tensor([[[True,True],[True,False]],[[True,False],[True,True]]],device=device)
    ids=torch.tensor([[[0,1],[1,2]],[[1,2],[0,2]]],device=device)
    projector=NativeGDNEventProjector(d,p,h,e,dtype=dtype).to(device)
    values={}
    values['read_before']=gdn_read(q,ids,gate,state,inp,out)
    updated=projector.write(state,q,feedback,mask,ids,gate)
    values['native_state_after']=updated
    after=gdn_read(q,ids,gate,updated,inp,out)
    values['native_read_after']=after
    loss=(after-0.3).square().mean()
    args=(state,q,gate,inp,out,*projector.parameters())
    grads=torch.autograd.grad(loss,args,create_graph=True)
    for i,g in enumerate(grads): values[f'native_grad_{i}']=g
    # Real sensor values are labels, not differentiable environment outputs.
    values['feedback_detached']=torch.tensor(
        torch.autograd.grad(loss,feedback,allow_unused=True,retain_graph=True)[0] is None)
    hv=torch.autograd.grad(sum(g.square().sum() for g in grads),state)[0]
    values['native_second_derivative']=hv
    return values


def task_gradient_example(device, *, seed=43):
    torch.manual_seed(seed)
    dtype=torch.float64;b,t,e,d,h,k=1,2,3,2,4,2
    def leaf(*shape): return torch.randn(*shape,dtype=dtype).to(device).requires_grad_()
    state=leaf(b,e,h,h);q=leaf(b,t,d);gate=leaf(b,t,k)
    inp=leaf(h,d);out=leaf(d,h);eta=torch.tensor(.03,device=device,dtype=dtype,requires_grad=True)
    ids=torch.tensor([[[0,1],[1,2]]],device=device)
    inner=(gdn_read(q,ids,gate,state,inp,out)-.1).square().mean()
    updated=gradient_state_update(inner,state,lr=eta,create_graph=True)
    outer=(gdn_read(q,ids,gate,updated,inp,out)+.3).square().mean()
    values={'linear_state_after':updated,'linear_outer_loss':outer.reshape(1)}
    for i,g in enumerate(torch.autograd.grad(outer,(state,q,gate,inp,out,eta))):
        values[f'linear_meta_grad_{i}']=g.reshape(-1)
    return values


def target_read(device, inputs):
    state,q,ids,gate,inp,out=(x.to(device) for x in inputs)
    return gdn_read(q,ids,gate,state,inp,out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or 'A100' not in torch.cuda.get_device_name(0):
        raise RuntimeError('this comparison must run on an exposed A100')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(347)
    b,t,e,d,h,k=1,51,32,128,256,4
    state=.02*torch.randn(b,e,h,h)
    q=torch.randn(b,t,d);ids=torch.rand(b,t,e).topk(k,dim=-1).indices
    gate=torch.randn(b,t,k).softmax(dim=-1)
    inp=torch.randn(h,d)/(d**.5);out=torch.randn(d,h)/(h**.5)
    inputs=(state,q,ids,gate,inp,out)
    cpu=target_read('cpu',inputs); gpu=target_read('cuda',inputs)
    checks={}
    compare('target_shape_fp32_read',cpu,gpu,checks,atol=5e-5,rtol=1e-4)
    for name,func in [('native',native_example),('linear_e2e',task_gradient_example)]:
        a=func('cpu');z=func('cuda')
        for key in a:
            if a[key].dtype == torch.bool:
                checks[f'{name}_{key}']={'pass':bool(a[key] and z[key]),'value':bool(z[key])}
            else:
                compare(f'{name}_{key}',a[key],z[key],checks,atol=1e-9,rtol=1e-8)
    torch.cuda.synchronize()
    result={'status':'pass' if all(x['pass'] for x in checks.values()) else 'fail',
            'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
            'target_shape':{'B':b,'T':t,'E':e,'D':d,'H':h,'K':k,
                            'state_bytes':state.numel()*state.element_size()},
            'checks':checks,
            'limitations':['synthetic fixed routes and feedback; no real robot data',
                           'reference only; no full LingBot model or native fused GDN kernels',
                           'numeric verification only, not performance or quality benchmark']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='pass': raise SystemExit(1)


if __name__=='__main__': main()
