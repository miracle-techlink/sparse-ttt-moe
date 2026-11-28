import re,collections,heapq
p='/home/liuyue/sparse-ttt-a100-20261127-ytSeTg/lingbot-e2e-probe/phase-trace.json'
head=re.compile(r'"cat":\s*"([^"]+)",\s*"name":\s*"([^"]+)"')
tm=re.compile(r'"ts":\s*([\d.]+),\s*"dur":\s*([\d.]+)')
stat=collections.defaultdict(lambda:[0,0.,0.]); wait=None
with open(p,encoding='utf8') as f:
 for line in f:
  if wait:
   m=tm.search(line)
   if m:
    t,d=map(float,m.groups()); cat,name=wait;wait=None
    if cat in ('user_annotation','cpu_op','cuda_runtime','kernel'):
     s=stat[(cat,name)];s[0]+=1;s[1]+=d;s[2]=max(s[2],d)
   elif '}' in line: wait=None
  elif '"cat"' in line and '"name"' in line:
   m=head.search(line)
   if m:
    wait=m.groups(); mt=tm.search(line)
    if mt:
     cat,name=wait;t,d=map(float,mt.groups());s=stat[(cat,name)];s[0]+=1;s[1]+=d;s[2]=max(s[2],d);wait=None
for cat in ('user_annotation','cpu_op','cuda_runtime','kernel'):
 print('CATEGORY',cat)
 for (c,n),(cnt,total,mx) in heapq.nlargest(15,((k,v) for k,v in stat.items() if k[0]==cat),key=lambda x:x[1][1]): print(cnt,round(total/1000,1),round(mx/1000,1),n[:170])
