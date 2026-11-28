#!/usr/bin/env python3
"""Read one warmed-up Nsight SQLite export; attribute kernels by launch time.

NVTX-instrumented hooks run outside Dynamo, perturb scheduling, and must never
be substituted for non-profiler E2E latency. GPU service sums can overlap.
"""
import argparse,bisect,collections,json,sqlite3,statistics

def extract(path):
 c=sqlite3.connect(path)
 raw=list(c.execute('''select n.start,n.end,coalesce(n.text,s.value),n.globalTid from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null order by n.start'''))
 names={'ttt_route','ttt_down_projection','ttt_direct_bank_read','ttt_up_projection_and_add'}
 ranges=[r for r in raw if r[2] in names]
 out={n:{'calls':0,'host_ms':[],'cuda_launches':0,'cuda_synchronizes':0,'gpu_kernel_ns':0,'gpu_kernels':0} for n in names}
 for start,end,name,tid in ranges: out[name]['calls']+=1;out[name]['host_ms'].append((end-start)/1e6)
 keys=[r[0] for r in ranges]
 kernels=collections.defaultdict(list)
 for corr,gs,ge,pid in c.execute('select correlationId,start,end,globalPid from CUPTI_ACTIVITY_KIND_KERNEL'):
  kernels[corr].append((gs,ge,pid))
 for start,tid,name,corr in c.execute('''select r.start,r.globalTid,s.value,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id order by r.start'''):
  i=bisect.bisect_right(keys,start)-1
  if i<0:continue
  a,b,section,rtid=ranges[i]
  if start>=b or tid is None or rtid is None or tid>>24!=rtid>>24:continue
  if name.startswith(('cudaLaunchKernel','cuLaunchKernel')):out[section]['cuda_launches']+=1
  if name.startswith(('cudaStreamSynchronize','cudaDeviceSynchronize','cuStreamSynchronize','cuCtxSynchronize')):out[section]['cuda_synchronizes']+=1
  # Multiple GPU launches with the same correlation are accounted individually.
  if corr is not None and name.startswith(('cudaLaunchKernel','cuLaunchKernel')):
   for gs,ge,pid in kernels[corr]:
    if pid is not None and pid>>24==tid>>24:
     out[section]['gpu_kernels']+=1;out[section]['gpu_kernel_ns']+=ge-gs
 for name,vals in out.items():
  xs=vals.pop('host_ms');vals['host_range_p50_ms']=statistics.median(xs) if xs else None
  vals['gpu_kernel_service_ms_sum']=vals.pop('gpu_kernel_ns')/1e6
 c.close()
 return {'source':path,'sections':out,'limitations':['NVTX-instrumented hooks force a graph break; no performance claims from these timings', 'GPU kernels assigned by launch API time, not GPU completion; service sums may overlap', 'CPU ranges include enqueue and synchronization, do not add them to kernel service times']}

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('sqlite');p.add_argument('--output');a=p.parse_args();s=json.dumps(extract(a.sqlite),indent=2)
 if a.output:open(a.output,'w').write(s+'\n')
 print(s)
