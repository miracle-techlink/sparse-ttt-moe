import contextlib, io, json, time, statistics, torch
import numpy as np
from PIL import Image
from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe

torch.set_num_threads(8)
path='/mnt/oss/liuyue/LingBotVLA_10000step_20260920/final_checkpoint/global_step_10000/hf_ckpt'
t0=time.perf_counter()
server=LingbotVLAv2Server(path_to_pi_model=path,robot_norm_path='not-used-for-synthetic',use_bf16=True,use_fp32=False,use_compile=False)
model=server.vla.model
model_load_s=time.perf_counter()-t0
print('MODEL_LOADED seconds=',round(model_load_s,2),flush=True)
modules=[m for m in model.modules() if isinstance(m,moe.Qwen2TokenMoeBlock)]
print('MOE_LAYERS',len(modules),'MOE_MODES',sorted(set(m._moe_implementation for m in modules)), 'ROBBY_PRESENT',moe.robby_moe_forward is not None,flush=True)
print('CONF',json.dumps({k:getattr(server.config,k,None) for k in ('num_steps','chunk_size','expert_hidden_size','token_num_experts','token_top_k','max_state_dim','max_action_dim','attention_implementation','use_cache')}),flush=True)
imgs=[Image.fromarray(np.zeros((224,224,3),dtype=np.uint8)) for _ in range(3)]
t=time.perf_counter(); processed=server.processor.image_processor(images=imgs,return_tensors='pt'); text=server.processor.tokenizer('pick up the object',return_tensors='pt'); cpu_preprocess_ms=(time.perf_counter()-t)*1000
pixels=processed['pixel_values'].reshape(1,3,-1,processed['pixel_values'].shape[-1]).cuda().to(torch.bfloat16)
grid=processed['image_grid_thw'].reshape(1,3,3).cuda(); masks=torch.ones((1,3),dtype=torch.bool,device='cuda')
tokens=text['input_ids'].cuda(); token_mask=text['attention_mask'].cuda().bool();state=torch.zeros((1,server.config.max_state_dim),dtype=torch.bfloat16,device='cuda')
noise=torch.randn((1,server.config.n_action_steps,server.config.max_action_dim),dtype=torch.bfloat16,device='cuda')
args=(pixels,masks,tokens,token_mask,state)
kwargs={'noise':noise.clone(),'image_grid_thw':grid}
print('INPUT', 'pixel',tuple(pixels.shape),'grid',grid.cpu().tolist(),'lang',tuple(tokens.shape),'state',tuple(state.shape),'noise',tuple(noise.shape), 'processor_ms',cpu_preprocess_ms,flush=True)
counts={'robby_attempt':0,'robby_failed':0,'fallback_forward':0}
orig_robby=moe.robby_moe_forward; orig_fallback=moe.Qwen2FusedExperts.forward
if orig_robby is not None:
 def instrument_robby(*a,**kw):
  counts['robby_attempt']+=1
  try: return orig_robby(*a,**kw)
  except Exception:
   counts['robby_failed']+=1
   raise
 moe.robby_moe_forward=instrument_robby
def instrument_fallback(self,*a,**kw):
 counts['fallback_forward']+=1
 return orig_fallback(self,*a,**kw)
moe.Qwen2FusedExperts.forward=instrument_fallback
with torch.inference_mode():
 torch.cuda.synchronize(); st=time.perf_counter(); out=model.sample_actions(*args,**kwargs);torch.cuda.synchronize()
 first_ms=(time.perf_counter()-st)*1000
 print('FIRST',round(first_ms,3),'shape',tuple(out.shape),'finite',bool(torch.isfinite(out).all()),'backend_counts',counts,flush=True)
 if out.shape != noise.shape or not bool(torch.isfinite(out).all()):raise RuntimeError('synthetic output invalid')
moe.robby_moe_forward=orig_robby;moe.Qwen2FusedExperts.forward=orig_fallback
warm=[]; elapsed=[]
with torch.inference_mode():
 for i in range(2+10):
  kwargs['noise']=noise.clone()  # sample_actions mutates its input; excluded from the timed interval
  torch.cuda.synchronize(); st=time.perf_counter()
  with contextlib.redirect_stdout(io.StringIO()): out=model.sample_actions(*args,**kwargs)
  torch.cuda.synchronize(); ms=(time.perf_counter()-st)*1000
  (warm if i<2 else elapsed).append(ms); print('ITER',i,round(ms,3),flush=True)
 if not bool(torch.isfinite(out).all()):raise RuntimeError('nonfinite timed output')
print('DONE',json.dumps({'first_ms':first_ms,'warm_ms':warm,'samples_ms':elapsed,'p50_ms':statistics.median(elapsed),'p95_ms':(sorted(elapsed)[8]*.45+sorted(elapsed)[9]*.55), 'model_load_s':model_load_s,'processor_once_ms':cpu_preprocess_ms,'shape':list(out.shape),'counts':counts,'scope':'model.sample_actions with ready GPU tensors; excludes image preprocessing, H2D, robot transport; no profiler; eager vision and joint attention, no torch.compile'}),flush=True)

# Instrument one additional rollout; times and trace are excluded from the
# no-profiler sample distribution above. Each wrapper synchronizes explicitly.
from torch.profiler import ProfilerActivity, profile, record_function
import functools, os
phase={}
def wrap_phase(label, func):
 @functools.wraps(func)
 def run(*a,**kw):
  torch.cuda.synchronize(); start=time.perf_counter()
  with record_function(label): out=func(*a,**kw)
  torch.cuda.synchronize(); phase.setdefault(label,[]).append((time.perf_counter()-start)*1000)
  return out
 return run
model.embed_prefix=wrap_phase('vision_and_prefix_embedding',model.embed_prefix)
old_forward=model.qwenvl_with_expert.forward
@functools.wraps(old_forward)
def forward(*a,**kw):
 inputs=kw.get('inputs_embeds')
 if inputs is not None and inputs[0] is not None and inputs[1] is None:
  return wrap_phase('prefix_transformer',old_forward)(*a,**kw)
 return old_forward(*a,**kw)
model.qwenvl_with_expert.forward=forward
model.predict_velocity=wrap_phase('denoise_step',model.predict_velocity)
kwargs['noise']=noise.clone()
with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,profile_memory=False) as prof:
 with contextlib.redirect_stdout(io.StringIO()): model.sample_actions(*args,**kwargs)
 torch.cuda.synchronize()
prof.export_chrome_trace('phase-trace.json')
print('INSTRUMENTED_PHASES',json.dumps(phase),flush=True)
