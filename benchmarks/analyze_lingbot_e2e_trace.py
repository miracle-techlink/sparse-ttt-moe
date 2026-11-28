#!/usr/bin/env python3
"""Analyze nested NVTX ranges in the isolated LingBot feedback nsys trace.

Associates CUDA runtime launches with a range using launch host thread/time,
then follows CUPTI correlation IDs to GPU kernels. Nested ranges overlap:
never add range totals. CUDA services may overlap and are not E2E critical
path. The input must be produced with lingbot_e2e_trace_ranges.py.
"""
import argparse
import bisect
from collections import Counter,defaultdict
import json
import sqlite3
import statistics

NAMES=('captured_feedback_event','feedback_velocity_forward',
       'moe_block_forward','moe_eager_expert_loop','ttt_bank_gather',
       'ttt_first_matmul_tanh','ttt_second_matmul_combine','feedback_loss',
       'feedback_inner_backward_and_update')


def analyze(path):
    con=sqlite3.connect(path)
    ranges=defaultdict(list)
    sql='''select n.start,n.end,coalesce(n.text,s.value),n.globalTid
           from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null'''
    for start,end,name,tid in con.execute(sql):
        if name in NAMES:
            ranges[name].append((start,end,tid))
    per_thread=defaultdict(list)
    sql='''select r.start,r.end,r.globalTid,s.value,r.correlationId
           from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id order by r.start'''
    for start,end,tid,name,corr in con.execute(sql):
        per_thread[tid].append((start,end,name,corr))
    starts={tid:[x[0] for x in rows] for tid,rows in per_thread.items()}
    kernels=defaultdict(list)
    sql='''select k.correlationId,k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k
           left join StringIds s on k.demangledName=s.id'''
    for corr,start,end,name in con.execute(sql):
        kernels[corr].append((start,end,name or '<unnamed>'))
    sections={}
    for name in NAMES:
        rows=ranges[name]
        times=[(end-start)/1e6 for start,end,_ in rows]
        calls=Counter(); cuda_host_ms=Counter(); kcount=Counter(); kns=Counter()
        process_calls=Counter(); process_kns=0; process_kernel_count=0
        for begin,end,tid in rows:
            runtime=per_thread.get(tid,[]); start_list=starts.get(tid,[])
            lo=bisect.bisect_left(start_list,begin); hi=bisect.bisect_left(start_list,end)
            for rs,re,api,corr in runtime[lo:hi]:
                calls[api]+=1; cuda_host_ms[api]+=(re-rs)/1e6
                if 'LaunchKernel' in api:
                    for ks,ke,kernel in kernels.get(corr,[]):
                        kcount[kernel]+=1; kns[kernel]+=ke-ks
            # Autograd uses a worker host thread, so the NVTX thread alone
            # substantially undercounts backward. Count all CUDA API calls in
            # the same traced process and time window as a separate metric.
            for other_tid,worker_runtime in per_thread.items():
                if other_tid is None or tid is None or (other_tid >> 24)!=(tid >> 24):
                    continue
                worker_starts=starts[other_tid]
                lo=bisect.bisect_left(worker_starts,begin); hi=bisect.bisect_left(worker_starts,end)
                for rs,re,api,corr in worker_runtime[lo:hi]:
                    process_calls[api]+=1
                    if 'LaunchKernel' in api:
                        for ks,ke,kernel in kernels.get(corr,[]):
                            process_kernel_count+=1; process_kns+=ke-ks
        sections[name]={'nvtx_count':len(rows),'cpu_range_ms_sum':sum(times),
            'cpu_range_ms_p50':statistics.median(times) if times else None,
            'cuda_runtime_count':dict(calls),'cuda_runtime_host_ms_sum':dict(cuda_host_ms),
            'gpu_kernel_count':sum(kcount.values()),'gpu_kernel_service_ms_sum':sum(kns.values())/1e6,
            'same_process_all_threads_cuda_runtime_count':dict(process_calls),
            'same_process_all_threads_gpu_kernel_count':process_kernel_count,
            'same_process_all_threads_gpu_kernel_service_ms_sum':process_kns/1e6,
            'top_gpu_kernels_by_total_ms':[{'name':k,'count':kcount[k],'service_ms':kns[k]/1e6}
                                        for k in sorted(kns,key=kns.get,reverse=True)[:15]]}
    con.close()
    return {'source':path,'sections':sections,'limitations':[
        'one warmup, one separately instrumented event; do not use as production or E2E time',
        'each range reports same-NVTX-thread and same-process-all-thread metrics separately; all-thread uses CUDA API start times and can include other concurrent work in the process',
        'ranges nest; never add totals, and API times are not full Python/CPU execution times',
        'GPU kernel service durations may overlap and are not an E2E critical-path decomposition',
        'reference uses eager Python expert loops; data mapping is diagnostic, not verified physical supervision']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite');p.add_argument('--output',required=True);a=p.parse_args()
    text=json.dumps(analyze(a.sqlite),indent=2,allow_nan=False)+'\n'
    open(a.output,'w').write(text);print(text)
