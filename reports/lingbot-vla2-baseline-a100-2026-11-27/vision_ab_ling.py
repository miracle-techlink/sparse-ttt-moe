import contextlib,io,json,time,statistics,types,torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe

torch.set_num_threads(8);torch.manual_seed(2026)
path='/mnt/oss/liuyue/LingBotVLA_10000step_20260920/final_checkpoint/global_step_10000/hf_ckpt'
t0=time.perf_counter()
server=LingbotVLAv2Server(path_to_pi_model=path,robot_norm_path='not-used-for-synthetic',use_bf16=True,use_fp32=False,use_compile=False)
model=server.vla.model
print('MODEL_LOADED_SECONDS',round(time.perf_counter()-t0,2),flush=True)
patches=[m for m in model.modules() if isinstance(m,Qwen3VLVisionPatchEmbed)]
assert len(patches)==1,(len(patches),[type(m) for m in patches])
patch=patches[0]
orig=patch.forward
print('VISION_PATCH', repr(patch.proj),'config',json.dumps({k:getattr(server.config,k,None) for k in ('num_steps','chunk_size','attention_implementation','use_cache','token_num_experts','token_top_k')}),flush=True)
imgs=[Image.fromarray(np.zeros((224,224,3),dtype=np.uint8)) for _ in range(3)]
processed=server.processor.image_processor(images=imgs,return_tensors='pt');text=server.processor.tokenizer('pick up the object',return_tensors='pt')
pixels=processed['pixel_values'].reshape(1,3,-1,processed['pixel_values'].shape[-1]).cuda().to(torch.bfloat16)
grid=processed['image_grid_thw'].reshape(1,3,3).cuda();masks=torch.ones((1,3),dtype=torch.bool,device='cuda')
tokens=text['input_ids'].cuda();token_mask=text['attention_mask'].cuda().bool();state=torch.zeros((1,server.config.max_state_dim),dtype=torch.bfloat16,device='cuda')
noise=torch.randn((1,server.config.n_action_steps,server.config.max_action_dim),dtype=torch.bfloat16,device='cuda')
args=(pixels,masks,tokens,token_mask,state)
def linear_patch(self,hidden_states):
    weight=self.proj.weight
    flat=hidden_states.view(-1,self.in_channels*self.temporal_patch_size*self.patch_size*self.patch_size).to(dtype=weight.dtype)
    return F.linear(flat,weight.view(self.embed_dim,-1),self.proj.bias)
def compare(a,b):
    a=a.float();b=b.float();v=a-b
    return {'max_abs':v.abs().max().item(),'mean_abs':v.abs().mean().item(),'relative_l2':(v.norm()/(a.norm()+1e-30)).item(),'cosine':F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item(),'same_exact':torch.equal(a,b)}
counts={'robby_attempt':0,'robby_failed':0,'fallback_forward':0}
orig_robby=moe.robby_moe_forward;orig_fallback=moe.Qwen2FusedExperts.forward
def inst_robby(*a,**kw):
 counts['robby_attempt']+=1
 try:return orig_robby(*a,**kw)
 except Exception: counts['robby_failed']+=1;raise
def inst_fallback(self,*a,**kw):counts['fallback_forward']+=1;return orig_fallback(self,*a,**kw)
moe.robby_moe_forward=inst_robby;moe.Qwen2FusedExperts.forward=inst_fallback
with torch.inference_mode():
 # Probe actual visual patch input produced by processor. It is exactly the raw flattened patch layout.
 flat=pixels.reshape(-1,pixels.shape[-1]);assert flat.shape[1]==patch.proj.weight[0].numel()
 conv=orig(flat); linear=linear_patch(patch,flat);torch.cuda.synchronize()
 print('PATCH_INPUT',tuple(flat.shape),'PATCH_DIFF',json.dumps(compare(conv,linear)),flush=True)
 def run():
  kwargs={'noise':noise.clone(),'image_grid_thw':grid}
  torch.cuda.synchronize();t0=time.perf_counter()
  with contextlib.redirect_stdout(io.StringIO()):out=model.sample_actions(*args,**kwargs)
  torch.cuda.synchronize();return out,(time.perf_counter()-t0)*1000
 raw,first_orig=run(); print('ORIGINAL_FIRST_MS',first_orig,'finite',bool(torch.isfinite(raw).all()),flush=True)
 patch.forward=types.MethodType(linear_patch,patch)
 new,first_lin=run(); print('LINEAR_FIRST_MS',first_lin,'finite',bool(torch.isfinite(new).all()),'ACTION_DIFF',json.dumps(compare(raw,new)),flush=True)
 print('MOE_PATH_COUNTS_ON_TWO_COMPARISONS',json.dumps(counts),flush=True)
 moe.robby_moe_forward=orig_robby;moe.Qwen2FusedExperts.forward=orig_fallback
 # Warmup and time original and replacement alternately; do not include noise.clone or profiler.
 def timed(mode,repeat):
  patch.forward=orig if mode=='conv3d' else types.MethodType(linear_patch,patch)
  vals=[]
  for _ in range(repeat):
   out,ms=run(); vals.append(ms)
   if not bool(torch.isfinite(out).all()): raise RuntimeError('non-finite '+mode)
  return vals
 wo=timed('conv3d',1);wl=timed('linear',2)
 oa=timed('conv3d',3); la=timed('linear',10); ob=timed('conv3d',3)
 result={'first_original_ms':first_orig,'first_linear_ms':first_lin,'original_warm_ms':wo,'linear_warm_ms':wl,'original_before_ms':oa,'linear_samples_ms':la,'original_after_ms':ob,'original_before_p50_ms':statistics.median(oa),'linear_p50_ms':statistics.median(la),'original_after_p50_ms':statistics.median(ob),'patch_difference':compare(conv,linear),'action_difference':compare(raw,new),'moe_two_comparisons_counts':counts,'scope':'GPU-ready tensors to model output, BF16 B1 three 224 images 10 denoise, eager vision and joint attention, Robby fused, no compile, excludes image preprocessing/H2D/network'}
 print('RESULT',json.dumps(result),flush=True)
 with open('vision-ab-result.json','w') as f:json.dump(result,f,indent=2)
