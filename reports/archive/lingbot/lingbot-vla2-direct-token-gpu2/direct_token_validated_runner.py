import os,time,json,statistics,unittest,sys,torch
from pathlib import Path
work=Path(__file__).resolve().parent
ready=work/'gpu2-ready-attempt4'; go=work/'gpu2-go-attempt4'
for path in (ready,go):
 try:path.unlink()
 except FileNotFoundError:pass
os.environ.setdefault('CUDA_LAUNCH_BLOCKING','0')
torch.manual_seed(557)
torch.zeros(1,device='cuda');torch.cuda.synchronize()
ready.write_text(str(os.getpid()))
for _ in range(300):
 if go.exists():break
 time.sleep(.1)
else:raise RuntimeError('No safe GPU2 ownership handshake')
print('GPU2_HANDSHAKE_COMPLETE',flush=True)
suite=unittest.defaultTestLoader.discover(str(work/'tests'),pattern='test_token_routed_direct.py')
result=unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful():sys.exit(1)
from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
from sparse_ttt.integrations.lingbot_vla2 import FastBank,token_read
B,T,E,K,D,H=1,51,32,4,128,256
q=(torch.randn(B,T,D,device='cuda')*.1).to(torch.bfloat16)
ids=torch.randn(B,T,E,device='cuda').topk(K,dim=-1).indices
g=torch.rand(B,T,K,device='cuda').to(torch.bfloat16)
w1=torch.randn(B,E,D,H,device='cuda')*.02
w2=torch.randn(B,E,H,D,device='cuda')*.02
bank=FastBank(w1,w2)
with torch.inference_mode():
 actual=token_routed_read(q,ids,g,w1,w2,trusted_route=True)
 reference=token_read(q,ids,g,bank,backend='torch')
 error=(actual-reference).float()
 rel=(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(reference)).item()
 maxerr=error.abs().max().item()
 cos=torch.nn.functional.cosine_similarity(actual.flatten(),reference.flatten(),dim=0).item()
 print('TARGET_ERROR',json.dumps({'max_absolute':maxerr,'relative_l2':rel,'cosine':cos,'shape':list(actual.shape)}),flush=True)
 torch.testing.assert_close(actual,reference,atol=1e-4,rtol=.05)
 if rel>.02 or cos<.999:raise RuntimeError('target relative error threshold exceeded')
 def bench(call):
  for _ in range(3):call()
  torch.cuda.synchronize();times=[]
  for _ in range(10):
   torch.cuda.synchronize();s=time.perf_counter();call();torch.cuda.synchronize();times.append((time.perf_counter()-s)*1000)
  return {'samples_ms':times,'p50_ms':statistics.median(times)}
 direct=bench(lambda:token_routed_read(q,ids,g,w1,w2,trusted_route=True))
 eager=bench(lambda:token_read(q,ids,g,bank,backend='torch'))
 report={'target':'B1,T51,E32,K4,D128,H256 BF16 state FP32','numeric':{'max_absolute':maxerr,'relative_l2':rel,'cosine':cos},'direct':direct,'torch':eager,'warning':'single session microbenchmark; no end-to-end, training or stable isolated GPU performance claim'}
 (work/'gpu2-target-attempt4.json').write_text(json.dumps(report,indent=2)+'\n')
 print('TARGET_RESULT',json.dumps(report),flush=True)
