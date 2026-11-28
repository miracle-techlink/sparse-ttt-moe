import torch,time,statistics,torch.nn.functional as F,json
assert torch.cuda.is_available()
torch.set_num_threads(8);torch.manual_seed(42)
torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
print('config',torch.__version__,torch.version.cuda,torch.backends.cudnn.version(),torch.backends.cudnn.enabled,torch.backends.cudnn.deterministic, flush=True)
x=torch.randn(768,3,2,16,16,device='cuda',dtype=torch.bfloat16)
w=torch.randn(1024,3,2,16,16,device='cuda',dtype=torch.bfloat16)*.02
b=torch.randn(1024,device='cuda',dtype=torch.bfloat16)*.02

def conv(): return F.conv3d(x,w,b,stride=(2,16,16)).reshape(768,1024)
def linear(): return F.linear(x.reshape(768,1536),w.reshape(1024,1536),b)
def chan(): return F.conv3d(x.to(memory_format=torch.channels_last_3d),w,b,stride=(2,16,16)).reshape(768,1024)

def measure(f):
 vals=[]
 for i in range(4):
  torch.cuda.synchronize();t=time.perf_counter();y=f();torch.cuda.synchronize();ms=(time.perf_counter()-t)*1000
  vals.append(ms)
 return y,vals
with torch.inference_mode():
 y,a=measure(conv);print('conv',a,flush=True)
 z,c=measure(linear);print('linear',c,flush=True)
 diff=(y.float()-z.float()).abs();print('diff max',diff.max().item(),'mean',diff.mean().item(),'rel_l2',torch.linalg.vector_norm(diff).item()/torch.linalg.vector_norm(y.float()).item(),'allclose',torch.allclose(y,z,atol=.02,rtol=.02),flush=True)
 z2,c2=measure(chan);print('channels_last_with_copy',c2,flush=True)
 d=(y.float()-z2.float()).abs();print('chan diff max',d.max().item(),'rel_l2',torch.linalg.vector_norm(d).item()/torch.linalg.vector_norm(y.float()).item(),flush=True)
# Probe one small input to identify operator dispatch, not representative timing.
small=x[:2].contiguous()
with torch.inference_mode(),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
 F.conv3d(small,w,b,stride=(2,16,16));torch.cuda.synchronize()
print('profile_ops',[(e.key,e.count) for e in prof.key_averages() if any(s in e.key for s in ('conv','cudnn','linear'))],flush=True)
