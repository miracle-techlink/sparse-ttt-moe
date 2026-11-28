import json,statistics,time,torch,torch.nn.functional as F
from pathlib import Path
torch.set_num_threads(8); torch.manual_seed(42)
torch.backends.cudnn.benchmark=False
x=torch.randn(768,3,2,16,16,device='cuda',dtype=torch.bfloat16)
w=torch.randn(1024,3,2,16,16,device='cuda',dtype=torch.bfloat16)*.02
b=torch.randn(1024,device='cuda',dtype=torch.bfloat16)*.02
out={}; ys={}
for deterministic in (True,False):
 torch.backends.cudnn.deterministic=deterministic
 vals=[]
 with torch.inference_mode():
  for i in range(4):
   torch.cuda.synchronize();t=time.perf_counter();y=F.conv3d(x,w,b,stride=(2,16,16)).reshape(768,1024);torch.cuda.synchronize();vals.append((time.perf_counter()-t)*1000)
  ys[str(deterministic)]=y
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
   F.conv3d(x[:2].contiguous(),w,b,stride=(2,16,16));torch.cuda.synchronize()
  ops=[e.key for e in prof.key_averages() if any(t in e.key for t in ('conv','cudnn'))]
 out[str(deterministic)]={'wall_ms':vals,'steady_median_last_three_ms':statistics.median(vals[1:]),'small_input_dispatch_ops':ops}
 print(deterministic,vals,ops,flush=True)
a=ys['True'].float();c=ys['False'].float();d=(a-c).abs()
out['difference']={'max_abs':d.max().item(),'mean_abs':d.mean().item(),'relative_l2':(torch.linalg.vector_norm(d)/torch.linalg.vector_norm(a)).item(),'allclose_atol_0.02_rtol_0.02':torch.allclose(a,c,atol=.02,rtol=.02)}
out['environment']={'torch':torch.__version__,'torch_cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'cudnn':torch.backends.cudnn.version(),'cudnn_benchmark':False,'num_threads':8,'dtype':'bfloat16','shape':[768,3,2,16,16],'weight_shape':[1024,3,2,16,16]}
print(json.dumps(out,indent=2),flush=True)
Path('/home/liuyue/sparse-ttt-a100-20261127-ytSeTg/lingbot-e2e-probe/cudnn-deterministic-conv.json').write_text(json.dumps(out,indent=2)+'\n')
