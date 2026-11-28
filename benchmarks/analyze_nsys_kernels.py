#!/usr/bin/env python3
"""Attribute GPU kernels to instrumented NVTX ranges via host launch IDs.

A kernel is attributed to a range when its CUDA launch API starts inside that
range, on any thread of that NVTX process. GPU work can execute after the range
ends. Per-range sums are GPU kernel service times, not elapsed wall time or
utilization, and may overlap each other, copies, or CPU work. The instrumented
ranges must be non-overlapping. This script reads an existing nsys SQLite
export and requires only Python's standard library.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import sqlite3
import statistics


def classify(name):
    # Categories are deliberately narrow; in particular not every copy is a
    # dtype cast, and "main_kernel" can aggregate different TileLang kernels.
    if name == 'main_kernel':
        return 'tilelang_main_kernel'
    if 'direct_copy_kernel' in name:
        return 'direct_copy'
    if 'FillFunctor' in name:
        return 'fill'
    if 'CUDAFunctor_add' in name:
        return 'add'
    if 'reduce_kernel' in name:
        return 'reduce'
    if 'gemm' in name.lower():
        return 'gemm'
    return 'other'


def analyze(path, skip):
    with sqlite3.connect(path) as db:
        ranges=list(db.execute('''SELECT n.start,n.end,COALESCE(n.text,s.value),n.globalTid
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE n.end IS NOT NULL ORDER BY n.start'''))
        starts=[row[0] for row in ranges if row[2]=='ttt_state_init']
        if skip < 0 or len(starts)<=skip:
            raise ValueError(f'{path}: cannot skip {skip} of {len(starts)} rollouts')
        cut=starts[skip]
        ranges=[row for row in ranges if row[0]>=cut and row[2] and row[2].startswith('ttt_')]
        if any(a[1]>b[0] for a,b in zip(ranges,ranges[1:])):
            raise ValueError('overlapping instrumented ranges need a different attribution method')
        keys=[r[0] for r in ranges]
        # Each range instance owns its own totals, allowing per-instance p50.
        per=[{'name':name,'tid':tid,'start':start,'end':end,'kernels':0,
              'service_ns':0,'classes':defaultdict(lambda:[0,0])}
             for start,end,name,tid in ranges]
        query='''SELECT r.start,r.globalTid,k.globalPid,k.start,k.end,s.value
                 FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                 JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON r.correlationId=k.correlationId
                 JOIN StringIds s ON k.demangledName=s.id
                 WHERE r.start>=? AND r.globalTid IS NOT NULL AND k.globalPid IS NOT NULL
                 AND (r.globalTid >> 24)=(k.globalPid >> 24) ORDER BY r.start'''
        for ts,tid,pid,gpu_start,gpu_end,name in db.execute(query,(cut,)):
            i=bisect_right(keys,ts)-1
            if i<0: continue
            row=per[i]
            if ts>=row['end'] or row['tid'] is None or (tid>>24)!=(row['tid']>>24): continue
            ns=gpu_end-gpu_start
            row['kernels']+=1
            row['service_ns']+=ns
            bucket=row['classes'][classify(name)]
            bucket[0]+=1
            bucket[1]+=ns
    groups=defaultdict(list)
    for row in per:
        groups[row['name']].append(row)
    rollouts=len(starts)-skip
    result={}
    for name,items in groups.items():
        totals=defaultdict(lambda:[0,0])
        for item in items:
            for category,(count,ns) in item['classes'].items():
                totals[category][0]+=count
                totals[category][1]+=ns
        result[name]={
            'range_count':len(items),
            'kernel_count_per_range_p50':statistics.median(i['kernels'] for i in items),
            'kernel_service_ms_per_range_p50':statistics.median(i['service_ns']/1e6 for i in items),
            'host_range_ms_p50':statistics.median((i['end']-i['start'])/1e6 for i in items),
            'kernel_count_per_rollout':sum(i['kernels'] for i in items)/rollouts,
            'categories_per_range_mean':{key:{'kernel_count':count/len(items),
                'kernel_service_ms':ns/len(items)/1e6} for key,(count,ns) in totals.items()}}
    return {'source':path,'rollouts':rollouts,'skipped':skip,'ranges':result,
            'note':('GPU kernels attributed by launch-API start timestamp and process, not GPU execution time; '
                    'kernels may execute outside the NVTX range. Service times are sums that can overlap CPU, '
                    'other streams or each other and do not imply a critical-path duration. '
                    'Background launches in the same process may be included; the named categories are narrow.')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite',nargs='+')
    p.add_argument('--skip',type=int,default=6,help='initial rollouts excluded (cold plus warmup)')
    p.add_argument('--output')
    args=p.parse_args()
    text=json.dumps([analyze(path,args.skip) for path in args.sqlite],indent=2)
    if args.output:
        with open(args.output,'w',encoding='utf-8') as f: f.write(text+'\n')
    print(text)

if __name__=='__main__':
    main()
