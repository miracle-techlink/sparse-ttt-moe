import os,time,json,statistics,torch
from pathlib import Path
work=Path(__file__).resolve().parent
ready=work/'gpu2-ready-attempt5';go=work/'gpu2-go-attempt5'
for p in (ready,go):
 try:p.unlink()
 except FileNotFoundError:pass
torch.manual_seed(557)
torch.zeros(1,device='cuda');torch.cuda.synchronize()
ready.write_text(str(os.getpid()))
for _ in range(300):
 if go.exists():break
 time.sleep(.1)
else:raise RuntimeError('No safe GPU2 ownership handshake')
from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
from sparse_ttt.integrations.lingbot_vla2 import FastBank,token_read
B,T,E,K,D,H=1,51,32,4,128,256
q=(torch.randn(B,T,D,device='cuda')*.1).to(torch.bfloat16)
ids=torch.randn(B,T,E,device='cuda').topk(K,dim=-1).indices
g=torch.rand(B,T,K,device='cuda').to(torch.bfloat16)
w1=torch.randn(B,E,D,H,device='cuda')*.02
w2=torch.randn(B,E,H,D,device='cuda')*.02
bank=FastBank(w1,w2)
call={'torch':lambda:token_read(q,ids,g,bank,backend='torch'), 'tilelang_existing':lambda:token_read(q,ids,g,bank,backend='tilelang'), 'direct':lambda:token_routed_read(q,ids,g,w1,w2,trusted_route=True)}
with torch.inference_mode():
 outputs={k:f() for k,f in call.items()}
 reference=outputs['torch']; comparisons={}
 for name,out in outputs.items():
  delta=out-reference
  comparisons[name]={'max_absolute':delta.abs().max().item(),'relative_l2':(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(reference)).item(),'cosine':torch.nn.functional.cosine_similarity(out.flatten(),reference.flatten(),dim=0).item()}
  torch.testing.assert_close(out,reference,atol=1e-4,rtol=.05)
 def bench(f):
  for _ in range(5):f()
  torch.cuda.synchronize();times=[]
  for _ in range(15):
   torch.cuda.synchronize();s=time.perf_counter();f();torch.cuda.synchronize();times.append((time.perf_counter()-s)*1000)
  xs=sorted(times);return {'samples_ms':times,'p50_ms':statistics.median(times),'p95_ms':xs[13]+.3*(xs[14]-xs[13])}
 # Interleave test order across three independently warmed variants; each
 # submeasurement is a contiguous batch, not a randomized paired trial.
 timings={name:bench(call[name]) for name in ('torch','tilelang_existing','direct')}
report={'status':'pass','shape':'B1,T51,E32,K4,D128,H256','q_dtype':str(q.dtype),'gates_dtype':str(g.dtype),'state_dtype':str(w1.dtype),'comparisons_against':'torch','comparisons':comparisons,'timings':timings,'warning':'single 15-sample contiguous measurement; synthetic microbenchmark only, not end-to-end; direct trusted_route omits validation'}
(work/'gpu2-threeway-attempt5.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
