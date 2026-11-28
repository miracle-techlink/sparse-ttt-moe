#!/usr/bin/env python3
"""Synthetic TTT layer profiler; not a complete VLA or robot benchmark."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from verify_a100 import environment, force_stable_router, make_input, make_model


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--backend',choices=['eager','emulated','tilelang','eager_analytic','emulated_analytic','tilelang_analytic','eager_native','emulated_native','tilelang_native'],default='eager')
    p.add_argument('--mode',choices=['online','meta'],default='online')
    p.add_argument('--dtype',choices=['float64','float32','float16','bfloat16'],default='float32')
    p.add_argument('--compute-dtype',choices=['none','float64','float32','float16','bfloat16'],default='none')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--experts',type=int,default=4)
    p.add_argument('--topk',type=int,default=2)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--hidden',type=int,default=64)
    p.add_argument('--sensor-dim',type=int,default=8)
    p.add_argument('--flow-steps',type=int,default=4)
    p.add_argument('--events',type=int,default=2,help='Sequential feedback events per repeated rollout')
    p.add_argument('--seed',type=int,default=123)
    p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--repeat',type=int,default=100)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--nvtx',action='store_true',help='Enable explicit NVTX ranges; adds instrumentation overhead')
    p.add_argument('--trace',default=None,help='Chrome trace from one additional profiler iteration, excluded from latency')
    p.add_argument('--output',default=None,help='Optional JSON report path')
    a=p.parse_args()
    if min(a.batch,a.experts,a.topk,a.width,a.hidden,a.sensor_dim,a.flow_steps,a.events,a.repeat,a.threads)<1 or a.topk>a.experts or a.warmup<0:
        p.error('dimensions/repeat/threads must be positive, topk<=experts, warmup>=0')
    return a


@contextmanager
def section(name, device, enabled):
    # record_function is useful in torch.profiler; explicit NVTX is separately
    # optional for nsys and may itself add CPU overhead.
    if enabled and device.type=='cuda':
        torch.cuda.nvtx.range_push(name)
    try:
        with record_function(name):
            yield
    finally:
        if enabled and device.type=='cuda':
            torch.cuda.nvtx.range_pop()


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def quantile(values, q):
    xs=sorted(values)
    pos=(len(xs)-1)*q
    i=int(pos)
    j=min(i+1,len(xs)-1)
    return xs[i]+(xs[j]-xs[i])*(pos-i)


def distribution(values):
    return {'p50':statistics.median(values),'p95':quantile(values,.95),'p99':quantile(values,.99),
            'min':min(values),'max':max(values)}


def make_work(model,data,a,device):
    def physical_step():
        with section('ttt_state_init',device,a.nvtx):
            state=model.initial_state(a.batch)
        for event in range(a.events):
            # Synthetic recorded actions/outcomes; carry W forward while
            # respecting event order. No action generation at intermediate events.
            with section('ttt_router_and_begin',device,a.nvtx):
                pending=model.begin_transition(data['context']+event*0.01,
                                               data['action']+event*0.02,state,data['active'])
            with section('ttt_physical_inner_grad_and_commit',device,a.nvtx):
                state,_,_=model.commit(state,pending,data['outcome']-event*0.03,
                                       exact_meta=(a.mode=='meta'))
        with section('ttt_action_flow_all_steps',device,a.nvtx):
            output=model.action_flow(data['context']+a.events*0.01,data['noise'],state,
                                     steps=a.flow_steps,active=data['active'])
        return output
    def run():
        if a.mode=='online':
            with torch.no_grad():
                physical_step()
        else:
            output=physical_step()
            with section('ttt_outer_meta_backward',device,a.nvtx):
                loss=0.5*(output-data['action_target']).square().mean()
                torch.autograd.grad(loss,tuple(model.parameters()),allow_unused=False)
    return run


def execute(a):
    if a.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no A100 profiling was performed')
    if a.backend.startswith('tilelang') and a.device!='cuda':
        raise RuntimeError('tilelang backend requires CUDA; no silent CPU fallback')
    effective_compute=a.dtype if a.compute_dtype=='none' else a.compute_dtype
    if a.backend.startswith('tilelang') and effective_compute not in ('float16','bfloat16'):
        raise RuntimeError('tilelang expert BMM requires FP16/BF16; select --compute-dtype when state is FP32')
    device=torch.device(a.device)
    dtype=getattr(torch,a.dtype)
    compute_dtype=None if a.compute_dtype=='none' else getattr(torch,a.compute_dtype)
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(a.seed)
    model=make_model(a,device,dtype,a.backend,compute_dtype)
    force_stable_router(model)
    data=make_input(a,device,dtype)
    run=make_work(model,data,a,device)

    # The first execution is measured separately and forces any lazy JIT for
    # this chosen mode/backend. Model construction is outside this interval.
    sync(device)
    cold_start=time.perf_counter()
    run()
    sync(device)
    cold_first_ms=1000*(time.perf_counter()-cold_start)
    # Extra warmup is configurable; zero means timing starts after just the
    # first execution and does NOT establish steady-state behavior.
    for _ in range(a.warmup):
        run()
    sync(device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)

    # Synchronized host interval includes Python launch + GPU work, but no
    # external sensor, environment, data loading, FSDP or optimizer.
    host=[]
    for _ in range(a.repeat):
        sync(device)
        start=time.perf_counter()
        run()
        sync(device)
        host.append(1000*(time.perf_counter()-start))

    # Separate CUDA-event measurement. Events track the current stream; this
    # harness creates no side streams. No synchronization is inserted between
    # each step, so this series differs in scheduling from host-wall results.
    device_times=None
    if device.type=='cuda':
        event_pairs=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(a.repeat)]
        for start_ev,end_ev in event_pairs:
            start_ev.record()
            run()
            end_ev.record()
        sync(device)
        device_times=[start.elapsed_time(end) for start,end in event_pairs]

    # Derive persistent state size from W0 rather than allocating another
    # session state, which would contaminate the measured memory peak.
    state_bytes=a.batch*(model.w0_1.numel()*model.w0_1.element_size()
                         +model.w0_2.numel()*model.w0_2.element_size())
    result={'status':'ok','purpose':'synthetic reference layer; not end-to-end model or robot latency',
            'configuration':vars(a),'environment':environment(device),
            'cold_first_execution_wall_ms':cold_first_ms,
            'cold_measurement_scope':'first workload execution after model/input construction; includes any lazy JIT',
            'additional_warmup_iterations':a.warmup,
            'steady_state_note':('zero extra warmup: this measurement is not a demonstrated steady state'
                                 if a.warmup==0 else 'additional warmup was run; convergence still requires inspection'),
            'host_synchronized_wall_ms':distribution(host),
            'cuda_event_current_stream_ms':distribution(device_times) if device_times else None,
            'fast_state_bytes_all_trajectories':state_bytes,
            'fast_state_bytes_per_trajectory':state_bytes//a.batch,
            'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            'cuda_peak_reserved_bytes':torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None,
            'limitations':['each timed iteration resets to W0, then carries state through events sequentially',
                           'synthetic logged actions/outcomes; generates one action block only after the final event',
                           'functional dense scatter, finite/version checks can synchronize; not production kernel efficiency',
                           'no real vision, sensor transport, data loader, distributed/FSDP or optimizer',
                           'instrumented Python/record_function ranges included; profiler trace measured separately',
                           'CUDA events cover only current stream and run in a separate unsynchronized loop',
                           'cold first execution and profiler iteration excluded from reported latency',
                           'first execution is not full process/model-construction cold-start time']}
    if a.trace:
        path=Path(a.trace)
        path.parent.mkdir(parents=True,exist_ok=True)
        activities=[ProfilerActivity.CPU]
        if device.type=='cuda': activities.append(ProfilerActivity.CUDA)
        with profile(activities=activities,record_shapes=True,profile_memory=True) as prof:
            run()
            sync(device)
        prof.export_chrome_trace(str(path))
        result['trace']=str(path)
    return result


def main():
    a=options()
    torch.set_num_threads(a.threads)
    try:
        result=execute(a)
    except Exception as exc:
        result={'status':'error','configuration':vars(a),'error_type':type(exc).__name__,
                'error':str(exc),'traceback':traceback.format_exc(),
                'warning':'No timing should be interpreted as completed.'}
    text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    if a.output:
        path=Path(a.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text+'\n',encoding='utf-8')
    print(text)
    return 0 if result['status']=='ok' else 2


if __name__=='__main__':
    sys.exit(main())
