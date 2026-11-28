#!/usr/bin/env python3
"""Compare launch/sync counts inside profiled NVTX ranges, excluding initial rollouts.

Counts refer to host API calls attributed by start timestamp to non-overlapping
instrumented ranges on any thread of the NVTX process. Durations are inclusive host durations;
they are neither GPU utilization nor an attribution of end-to-end savings.
"""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
import sqlite3
import statistics


def analyze(path, skip):
    with sqlite3.connect(path) as db:
        ranges = list(db.execute('''SELECT n.start,n.end,COALESCE(n.text,s.value),n.globalTid
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
            WHERE n.end IS NOT NULL ORDER BY n.start'''))
        starts = [r[0] for r in ranges if r[2] == 'ttt_state_init']
        if len(starts) <= skip:
            raise ValueError(f'{path}: only {len(starts)} rollouts; cannot skip {skip}')
        cut = starts[skip]
        ranges = [r for r in ranges if r[0] >= cut and r[2] and r[2].startswith('ttt_')]
        if any(a[1] > b[0] for a,b in zip(ranges,ranges[1:])):
            raise ValueError('overlapping ranges need a different attribution method')
        keys = [r[0] for r in ranges]
        stats = defaultdict(lambda: {'instances':0,'durations_ms':[], 'launches':0,'syncs':0,'copies':0})
        for start,end,name,tid in ranges:
            stats[name]['instances'] += 1
            stats[name]['durations_ms'].append((end-start)/1e6)
        q = '''SELECT r.start,r.globalTid,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
               JOIN StringIds s ON r.nameId=s.id WHERE r.start>=? ORDER BY r.start'''
        for ts,tid,name in db.execute(q,(cut,)):
            i=bisect_right(keys,ts)-1
            if i<0: continue
            start,end,section,expected_tid=ranges[i]
            if ts>=end or tid is None or expected_tid is None or tid >> 24 != expected_tid >> 24: continue
            st=stats[section]
            if name.startswith(('cudaLaunchKernel','cuLaunchKernel')): st['launches']+=1
            if name.startswith(('cudaStreamSynchronize','cudaDeviceSynchronize','cuStreamSynchronize','cuCtxSynchronize')): st['syncs']+=1
            if name.startswith(('cudaMemcpy','cuMemcpy')): st['copies']+=1
    rollouts=len(starts)-skip
    result={}
    for name,st in stats.items():
        result[name]={'range_count':st['instances'], 'host_range_p50_ms':statistics.median(st['durations_ms']),
                      'launches_per_rollout':st['launches']/rollouts,
                      'syncs_per_rollout':st['syncs']/rollouts,'copies_per_rollout':st['copies']/rollouts}
    return {'source':path,'rollouts':rollouts,'skipped':skip,'ranges':result,
            'note':'API calls from threads in the NVTX process during each range; background work can be included. Host ranges include waits; counts cover instrumented ranges only.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sqlite',nargs='+')
    p.add_argument('--skip',type=int,default=6,help='initial rollout count to exclude (cold + warmup)')
    p.add_argument('--output')
    a=p.parse_args()
    text=json.dumps([analyze(path,a.skip) for path in a.sqlite],indent=2)
    if a.output:
        with open(a.output,'w') as f: f.write(text+'\n')
    print(text)

if __name__=='__main__': main()
