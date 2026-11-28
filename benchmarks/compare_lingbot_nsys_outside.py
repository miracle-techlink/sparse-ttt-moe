import sqlite3,bisect,collections,json,sys

def read(path):
 db=sqlite3.connect(path);names={'ttt_route','ttt_down_projection','ttt_direct_bank_read','ttt_up_projection_and_add'}
 rr=[(a,b,n,tid) for a,b,n,tid in db.execute('select n.start,n.end,coalesce(n.text,s.value),n.globalTid from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null order by n.start') if n in names]
 starts=[r[0] for r in rr];infos={};cpu=collections.Counter();cnt=collections.Counter()
 for ts,end,tid,name,corr in db.execute('select r.start,r.end,r.globalTid,s.value,r.correlationId from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id'):
  i=bisect.bisect_right(starts,ts)-1;section='outside'
  if i>=0 and ts<rr[i][1] and tid is not None and rr[i][3] is not None and tid>>24==rr[i][3]>>24:section=rr[i][2]
  infos[corr]=(section,tid,name);cpu[(section,name)]+=end-ts;cnt[(section,name)]+=1
 gpu=collections.Counter();gputime=collections.Counter()
 for start,end,pid,corr,name in db.execute('select k.start,k.end,k.globalPid,k.correlationId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id'):
  match=infos.get(corr);section=match[0] if match and pid is not None and match[1] is not None and pid>>24==match[1]>>24 else 'unmatched'
  gpu[(section,name)]+=1;gputime[(section,name)]+=end-start
 return dict(gpu=gpu,gputime=gputime,cpu=cpu,cnt=cnt)
base=read(sys.argv[1]);ttt=read(sys.argv[2])
for title,data in [('baseline',base),('ttt',ttt)]:
 print('\n',title)
 for section in ('outside','unmatched','ttt_route','ttt_down_projection','ttt_direct_bank_read','ttt_up_projection_and_add'):
  print(section,'kernels',sum(v for (s,n),v in data['gpu'].items() if s==section),'gpu_ms',round(sum(v for (s,n),v in data['gputime'].items() if s==section)/1e6,3),'runtime_cpu_ms',round(sum(v for (s,n),v in data['cpu'].items() if s==section)/1e6,3))
 for target in ('_moe_gate_up_grouped_kernel','_moe_down_grouped_kernel','flash::','gatherTopK','softmax','direct_copy','fill'):
  print(target,'outside count',sum(v for (s,n),v in data['gpu'].items() if s=='outside' and target.lower() in n.lower()))
print('\nOUTSIDE largest deltas')
keys=set(base['gpu'])|set(ttt['gpu']);diff=[]
for k in keys:
 if k[0]=='outside':
  d=ttt['gpu'].get(k,0)-base['gpu'].get(k,0)
  if d:diff.append((abs(d),d,base['gpu'].get(k,0),ttt['gpu'].get(k,0),k[1]))
for _,d,a,b,n in sorted(diff,reverse=True)[:25]:print(f'{d:+6} {a:5} {b:5} {n[:180]}')
