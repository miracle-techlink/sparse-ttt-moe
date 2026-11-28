#!/usr/bin/env python3
"""Paired, synthetic LingBot-VLA 2.0 sampling benchmark (never training).

Run in an environment where the *isolated* LingBot source, checkpoint and
Qwen3-VL assets are available. The model is loaded strictly via the upstream
server. A plugin may attach a read-only TTT module before any compilation;
its mutable state is not updated during the denoising loop. Results are JSON,
with cold/warm timing separate from profiler-instrumented stage observations.
"""
import argparse
import contextlib
import functools
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--plugin',help='module:callable; invoked as attach(model, Namespace(**plugin_args))')
    p.add_argument('--plugin-args',default='{}',help='JSON object passed to plugin')
    p.add_argument('--paired',action='store_true',help='Bracket no-hook baseline, attached zero/nonzero TTT, and no-hook baseline in one process')
    p.add_argument('--paired-pipeline',action='store_true',help='In each paired no-hook/nonzero stage also measure warmed synthetic CPU preprocessing + H2D + model + D2H')
    p.add_argument('--paired-max-warmup',type=int,default=20)
    p.add_argument('--paired-stable-warmups',type=int,default=2)
    p.add_argument('--compile',action='store_true',help='Use upstream deploy compile wrappers for sample_actions, joint model and predict_velocity')
    p.add_argument('--dynamo-recompile-limit',type=int,help='Optional explicit TorchDynamo per-code-object recompilation limit; omit to retain environment default')
    p.add_argument('--flow-steps',type=int,default=10)
    p.add_argument('--images',type=int,default=3); p.add_argument('--image-size',type=int,default=224)
    p.add_argument('--image-mode',choices=['zeros','random'],default='zeros')
    p.add_argument('--prompt',default='pick up the object')
    p.add_argument('--seed',type=int,default=2026); p.add_argument('--threads',type=int,default=8)
    p.add_argument('--warmup',type=int,default=5); p.add_argument('--repeat',type=int,default=30)
    p.add_argument('--pipeline-repeat',type=int,default=10,help='Additional CPU processor + transfers + model samples; 0 disables')
    p.add_argument('--pipeline-warmup',type=int,default=2,help='Warmups specific to CPU preprocessing + transfer pipeline')
    p.add_argument('--pipeline-diagnostic',action='store_true',help='Separate synchronized host stage diagnostic, not a timed pipeline sample')
    p.add_argument('--phase-sample',action='store_true',help='One separately instrumented/synchronized rollout; not used for latency')
    p.add_argument('--kernel-check',action='store_true',help='Separate profiled rollout listing actual FlashAttention CUDA kernels')
    p.add_argument('--feedback-repeat',type=int,default=0,help='Separate explicit synthetic feedback updates after sampling; not robot data')
    p.add_argument('--feedback-warmup',type=int,default=0,help='Untimed synthetic update warmups with increasing event IDs before measured updates')
    p.add_argument('--feedback-lr',type=float,default=0.01)
    p.add_argument('--reset-each',action='store_true',help='Reset plugin state before each plan, outside timing')
    p.add_argument('--self-check',action='store_true',help='Compare two repeated fixed-noise outputs after warmup')
    p.add_argument('--reference-output',help='Tensor saved by another run with identical input/config')
    p.add_argument('--save-output',help='Save action tensor for comparison (CPU)')
    p.add_argument('--expect-match',action='store_true',help='Fail if --reference-output differs beyond tolerances')
    p.add_argument('--atol',type=float,default=0.0); p.add_argument('--rtol',type=float,default=0.0)
    p.add_argument('--require-robby',action='store_true',help='Fail on MoE fallback instead of silently measuring it')
    p.add_argument('--require-flash-vision',action='store_true',help='Require vision config to request flash_attention_2')
    p.add_argument('--vision-patch',choices=['original','linear'],default='original',
                   help='linear is a diagnostic implementation change, not the original model')
    a=p.parse_args()
    if min(a.flow_steps,a.images,a.image_size,a.threads,a.repeat)<1 or a.warmup<0 or a.pipeline_repeat<0 or a.pipeline_warmup<0 or a.feedback_repeat<0 or a.feedback_warmup<0 or a.feedback_lr<0 or not math.isfinite(a.feedback_lr):
        p.error('flow-steps, images, size, threads and repeat must be positive; warmup/pipeline-repeat nonnegative')
    if a.feedback_warmup and not a.feedback_repeat: p.error('--feedback-warmup requires --feedback-repeat > 0')
    if a.dynamo_recompile_limit is not None and a.dynamo_recompile_limit<1: p.error('--dynamo-recompile-limit must be positive')
    if a.expect_match and not a.reference_output: p.error('--expect-match requires --reference-output')
    if a.paired and (not a.plugin or a.reset_each): p.error('--paired requires --plugin and does not allow --reset-each')
    if a.paired_pipeline and (not a.paired or a.pipeline_repeat<1): p.error('--paired-pipeline requires --paired and pipeline-repeat >= 1')
    if a.paired and (a.paired_max_warmup<a.warmup or a.paired_stable_warmups<1):
        p.error('paired max warmup must cover warmup; stable warmups must be positive')
    a.plugin_config=json.loads(a.plugin_args)
    if not isinstance(a.plugin_config,dict): p.error('--plugin-args must be a JSON object')
    return a


def qtile(xs,q):
    x=sorted(xs); z=(len(x)-1)*q; i=math.floor(z); j=min(i+1,len(x)-1)
    return x[i]+(z-i)*(x[j]-x[i])


def dist(xs):
    return {'n':len(xs),'p50_ms':statistics.median(xs),'p95_ms':qtile(xs,.95),
            'p99_ms':qtile(xs,.99),'min_ms':min(xs),'max_ms':max(xs),'samples_ms':xs}


def callable_from(spec):
    module,sep,attr=spec.partition(':')
    if not sep: raise ValueError('plugin must have form module:callable')
    return getattr(importlib.import_module(module),attr)



def configure_dynamo(args, torch):
    """Apply only explicitly requested per-process overrides before model load."""
    if args.dynamo_recompile_limit is not None:
        torch._dynamo.config.recompile_limit=args.dynamo_recompile_limit
    return {'recompile_limit':int(torch._dynamo.config.recompile_limit),
            'accumulated_recompile_limit':int(torch._dynamo.config.accumulated_recompile_limit)}


def main():
    a=parse_args()
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    dynamo_limits=configure_dynamo(a,torch)
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no silent fallback')
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    load_t=time.perf_counter()
    server=LingbotVLAv2Server(path_to_pi_model=a.checkpoint,robot_norm_path='not-used-for-synthetic',
                              use_bf16=True,use_fp32=False,use_compile=a.compile)
    model=server.vla.model
    sample_fn=server.sample_actions_fn
    # The deployment server wraps joint model and sample_actions in addition to
    # the lazy predict_velocity compile. A wrapped callable is not proof that
    # every operation is compiled: graph breaks/fallback must be inspected.
    if a.compile and not getattr(model,'_use_compile_predict_velocity',False):
        raise RuntimeError('compile requested but deploy velocity compile flag is disabled')
    model_load_s=time.perf_counter()-load_t
    model.config.num_steps=a.flow_steps
    cfg=model.qwenvl_with_expert.qwenvl.config
    attn={'root':getattr(cfg,'_attn_implementation',None),
          'text':getattr(cfg.text_config,'_attn_implementation',None),
          'vision':getattr(cfg.vision_config,'_attn_implementation',None),
          'joint':getattr(model.config,'attention_implementation',None)}
    if a.require_flash_vision and attn['vision']!='flash_attention_2':
        raise RuntimeError(f'vision config is {attn["vision"]!r}; flash_attention_2 required')
    handle=None
    if a.plugin and not a.paired:
        handle=callable_from(a.plugin)(model,argparse.Namespace(**a.plugin_config))
    if a.reset_each and (handle is None or not hasattr(handle,'reset')):
        raise RuntimeError('--reset-each requires a plugin handle with reset()')
    if a.vision_patch=='linear':
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
        mods=[m for m in model.modules() if isinstance(m,Qwen3VLVisionPatchEmbed)]
        if len(mods)!=1: raise RuntimeError(f'Expected one vision patch embed, got {len(mods)}')
        patch=mods[0]
        import types
        def linear_patch(self,x):
            w=self.proj.weight
            x=x.view(-1,self.in_channels*self.temporal_patch_size*self.patch_size*self.patch_size).to(dtype=w.dtype)
            return F.linear(x,w.view(self.embed_dim,-1),self.proj.bias)
        patch.forward=types.MethodType(linear_patch,patch)
    modules=[m for m in model.modules() if isinstance(m,moe.Qwen2TokenMoeBlock)]
    modes=sorted(set(m._moe_implementation for m in modules))
    if not modules: raise RuntimeError('No Qwen2TokenMoeBlock detected')
    original_fallback=moe.Qwen2FusedExperts.forward
    if a.require_robby:
        if modes!=['fused'] or moe.robby_moe_forward is None:
            raise RuntimeError(f'Robby fused MoE unavailable; modes={modes}, robby={moe.robby_moe_forward is not None}')
        def fallback_is_error(*args,**kwargs):
            raise RuntimeError('Robby MoE fell back to Qwen2FusedExperts.forward; run invalid')
        moe.Qwen2FusedExperts.forward=fallback_is_error
    rng=np.random.default_rng(a.seed)
    arrays=[(np.zeros((a.image_size,a.image_size,3),dtype=np.uint8) if a.image_mode=='zeros'
             else rng.integers(0,256,(a.image_size,a.image_size,3),dtype=np.uint8)) for _ in range(a.images)]
    imgs=[Image.fromarray(x) for x in arrays]
    image_hash=hashlib.sha256(b''.join(x.tobytes() for x in arrays)).hexdigest()
    def prepare_cpu():
        return (server.processor.image_processor(images=imgs,return_tensors='pt'),
                server.processor.tokenizer(a.prompt,return_tensors='pt'))
    def transfer(processed,text):
        pixels=processed['pixel_values'].reshape(1,a.images,-1,processed['pixel_values'].shape[-1]).to('cuda',dtype=torch.bfloat16)
        grid=processed['image_grid_thw'].reshape(1,a.images,3).to('cuda')
        masks=torch.ones((1,a.images),dtype=torch.bool,device='cuda')
        tokens=text['input_ids'].to('cuda'); token_mask=text['attention_mask'].to('cuda').bool()
        state=torch.zeros((1,server.config.max_state_dim),dtype=torch.bfloat16,device='cuda')
        return (pixels,masks,tokens,token_mask,state),grid
    def prepare():
        # Always construct/transfer normal tensors: sample_once runs under
        # inference_mode, but changing input dispatch keys recompiles Dynamo.
        with torch.inference_mode(False):
            return transfer(*prepare_cpu())
    def inference_signature(tensors,grid):
        return [bool(x.is_inference()) for x in (*tensors,grid)]
    def dynamo_snapshot():
        c=torch._dynamo.utils.counters
        return {'stats':dict(c['stats']),'graph_break':dict(c['graph_break'])}
    def dynamo_delta(before,after):
        return {group:{key:after[group].get(key,0)-before[group].get(key,0)
                        for key in set(before[group])|set(after[group])
                        if after[group].get(key,0)!=before[group].get(key,0)}
                for group in ('stats','graph_break')}
    torch.cuda.synchronize(); t=time.perf_counter(); inputs,grid=prepare(); torch.cuda.synchronize()
    first_processor_and_h2d_ms=(time.perf_counter()-t)*1000
    expected_input_inference_signature=inference_signature(inputs,grid)
    torch.manual_seed(a.seed)
    noise=torch.randn((1,server.config.n_action_steps,server.config.max_action_dim),dtype=torch.bfloat16,device='cuda')
    noise_hash=hashlib.sha256(noise.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
    def reset():
        if a.reset_each: handle.reset()
    def model_once(gpu_inputs,gpu_grid,local_noise):
        # Upstream sample_actions mutates noise in-place. Callers clone before timing.
        with contextlib.redirect_stdout(io.StringIO()):
            return sample_fn(*gpu_inputs,noise=local_noise,image_grid_thw=gpu_grid)
    def timed_model():
        reset(); local_noise=noise.clone(); torch.cuda.synchronize()
        t=time.perf_counter(); out=model_once(inputs,grid,local_noise); torch.cuda.synchronize()
        return out,(time.perf_counter()-t)*1000
    try:
        if a.paired:
            from paired_lingbot_sampling import execute
            attach=callable_from(a.plugin)
            paired=execute(a,model,server,inputs,grid,noise,
                           lambda m:attach(m,argparse.Namespace(**a.plugin_config)),dist,torch,F,
                           prepare=prepare,input_signature=inference_signature,
                           expected_signature=expected_input_inference_signature)
            result={'status':'ok','mode':'paired','checkpoint':a.checkpoint,'plugin':a.plugin,
                    'plugin_args':a.plugin_config,'configured_attention':attn,'compile_requested':a.compile,
                    'dynamo_limits':dynamo_limits,
                    'vision_patch':a.vision_patch,'moe_implementation_modes':modes,
                    'robby_available':moe.robby_moe_forward is not None,'robby_fallback_forbidden':a.require_robby,
                    'flow_steps':a.flow_steps,'batch':1,'images':a.images,'image_size':a.image_size,
                    'image_mode':a.image_mode,'lang_tokens':int(inputs[2].shape[-1]),
                    'pixel_shape':list(inputs[0].shape),'state_shape':list(inputs[4].shape),
                    'action_shape':list(noise.shape),'image_sha256':image_hash,'noise_sha256':noise_hash,
                    'seed':a.seed,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
                    'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(),
                    'model_load_s':model_load_s,'paired':paired}
            Path(a.output).parent.mkdir(parents=True,exist_ok=True)
            Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            print(json.dumps(result,indent=2,allow_nan=False))
            return
        with torch.inference_mode():
            out,cold_ms=timed_model()
            if tuple(out.shape)!=tuple(noise.shape) or not bool(torch.isfinite(out).all()):
                raise RuntimeError(f'invalid model output shape={tuple(out.shape)} or non-finite values')
            if a.save_output:
                Path(a.save_output).parent.mkdir(parents=True,exist_ok=True)
                torch.save(out.detach().cpu(),a.save_output)
            comparison=None
            if a.reference_output:
                ref=torch.load(a.reference_output,map_location='cpu',weights_only=True)
                candidate=out.detach().float().cpu(); ref=ref.float()
                if ref.shape!=candidate.shape: raise RuntimeError('reference output has different shape')
                delta=candidate-ref
                comparison={'max_abs':delta.abs().max().item(),'relative_l2':(delta.norm()/ref.norm().clamp_min(1e-30)).item(),
                            'cosine':F.cosine_similarity(candidate.flatten(),ref.flatten(),dim=0).item(),
                            'allclose':bool(torch.allclose(candidate,ref,atol=a.atol,rtol=a.rtol)),
                            'atol':a.atol,'rtol':a.rtol}
                if a.expect_match and not comparison['allclose']:
                    raise RuntimeError(f'candidate differs from reference: {comparison}')
            warm=[]
            for _ in range(a.warmup): _,ms=timed_model(); warm.append(ms)
            self_comparison=None
            if a.self_check:
                first,_=timed_model(); first=first.detach().float().cpu()
                second,_=timed_model(); second=second.detach().float().cpu()
                difference=second-first
                self_comparison={'max_abs':difference.abs().max().item(),
                  'relative_l2':(difference.norm()/first.norm().clamp_min(1e-30)).item(),
                  'cosine':F.cosine_similarity(first.flatten(),second.flatten(),dim=0).item(),
                  'bitwise_equal':bool(torch.equal(first,second))}
            torch.cuda.reset_peak_memory_stats()
            samples=[]
            for i in range(a.repeat):
                out,ms=timed_model(); samples.append(ms)
                print(f'model_sample {i+1}/{a.repeat}: {ms:.3f} ms',file=sys.stderr,flush=True)
            peak_alloc=torch.cuda.max_memory_allocated(); peak_reserved=torch.cuda.max_memory_reserved()
            if not bool(torch.isfinite(out).all()): raise RuntimeError('non-finite sampled output')
            pipeline=[]; pipeline_warm=[]; pipeline_dynamo=[]; pipeline_input_signatures=[]
            for i in range((a.pipeline_warmup if a.pipeline_repeat else 0)+a.pipeline_repeat):
                reset(); local_noise=noise.clone(); torch.cuda.synchronize()
                before=dynamo_snapshot(); t=time.perf_counter()
                local_inputs,local_grid=prepare()
                out=model_once(local_inputs,local_grid,local_noise)
                out.cpu(); torch.cuda.synchronize()
                elapsed=(time.perf_counter()-t)*1000; after=dynamo_snapshot()
                signature=inference_signature(local_inputs,local_grid); pipeline_input_signatures.append(signature)
                if signature!=expected_input_inference_signature:
                    raise RuntimeError(f'pipeline input is_inference mismatch: {signature} vs {expected_input_inference_signature}')
                is_warm=i<a.pipeline_warmup
                (pipeline_warm if is_warm else pipeline).append(elapsed)
                pipeline_dynamo.append({'iteration':i,'warmup':is_warm,'delta':dynamo_delta(before,after)})
                print(f'pipeline {i+1}: {elapsed:.3f} ms warmup={is_warm} stats_delta={pipeline_dynamo[-1]["delta"]["stats"]}',file=sys.stderr,flush=True)
            pipeline_diagnostic=None
            if a.pipeline_diagnostic:
                # Each explicit synchronization perturbs normal execution.
                # These components are not samples from the timed distribution.
                reset(); local_noise=noise.clone(); torch.cuda.synchronize(); t=time.perf_counter()
                with torch.inference_mode(False):
                    cpu_image,cpu_text=prepare_cpu()
                processor_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter()
                with torch.inference_mode(False):
                    gpu_inputs,gpu_grid=transfer(cpu_image,cpu_text)
                torch.cuda.synchronize(); h2d_ms=(time.perf_counter()-t)*1000
                if inference_signature(gpu_inputs,gpu_grid)!=expected_input_inference_signature:
                    raise RuntimeError('diagnostic input is_inference mismatch')
                t=time.perf_counter(); diag_output=model_once(gpu_inputs,gpu_grid,local_noise); torch.cuda.synchronize()
                model_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter(); diag_output.cpu(); torch.cuda.synchronize(); d2h_ms=(time.perf_counter()-t)*1000
                pipeline_diagnostic={'processor_ms':processor_ms,'h2d_and_state_ms':h2d_ms,
                                     'model_ms':model_ms,'d2h_ms':d2h_ms,
                                     'note':'one separately synchronized diagnostic rollout; not an additive p95 breakdown'}
            phases=None
            if a.phase_sample:
                # Instrumentation and synchronization change timings. Do not
                # use these numbers for the no-profiler model distribution.
                phases={}
                def wrap(label,fn):
                    @functools.wraps(fn)
                    def traced(*args,**kwargs):
                        torch.cuda.synchronize(); t=time.perf_counter()
                        result=fn(*args,**kwargs)
                        torch.cuda.synchronize(); phases.setdefault(label,[]).append((time.perf_counter()-t)*1000)
                        return result
                    return traced
                old_prefix=model.embed_prefix
                old_forward=model.qwenvl_with_expert.forward
                old_predict=model.predict_velocity
                old_compiled=getattr(model,'_compiled_predict_velocity',None)
                model.embed_prefix=wrap('vision_and_prefix_embedding',old_prefix)
                def forward(*args,**kwargs):
                    embeddings=kwargs.get('inputs_embeds')
                    if embeddings is not None and embeddings[0] is not None and embeddings[1] is None:
                        return wrap('prefix_transformer',old_forward)(*args,**kwargs)
                    return old_forward(*args,**kwargs)
                model.qwenvl_with_expert.forward=forward
                if a.compile and old_compiled is not None: model._compiled_predict_velocity=wrap('denoise_step',old_compiled)
                else: model.predict_velocity=wrap('denoise_step',old_predict)
                try:
                    reset(); model_once(inputs,grid,noise.clone()); torch.cuda.synchronize()
                finally:
                    model.embed_prefix=old_prefix; model.qwenvl_with_expert.forward=old_forward
                    model.predict_velocity=old_predict
                    if old_compiled is not None: model._compiled_predict_velocity=old_compiled
            kernel_check=None
            if a.kernel_check:
                from torch.profiler import profile, ProfilerActivity
                reset(); local_noise=noise.clone(); torch.cuda.synchronize()
                with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=False,profile_memory=False) as prof:
                    model_once(inputs,grid,local_noise); torch.cuda.synchronize()
                cuda_names=[e.name for e in prof.events() if e.device_type==torch.autograd.DeviceType.CUDA]
                flash_names=sorted({name for name in cuda_names if 'flash' in name.lower() or 'fmha' in name.lower()})
                from collections import Counter
                events=list(prof.events())
                cpu_names=Counter(e.name for e in events if e.device_type==torch.autograd.DeviceType.CPU)
                cuda_counts=Counter(cuda_names)
                prof.export_chrome_trace(os.environ['ROUTE_PROFILE_TRACE'])
                kernel_check={'cuda_event_count':len(cuda_names),
                              'matching_flash_or_fmha_kernel_names':flash_names,
                              'custom_op_cpu_events':{k:v for k,v in cpu_names.items() if 'token_routed_read' in k},
                              'cuda_name_counts':dict(cuda_counts),
                              'trace':os.environ['ROUTE_PROFILE_TRACE'],
                              'note':'Separate profiled warm rollout, tracking disabled. CUDA main_kernel names are generic; raw counts do not by themselves prove attribution.'}

            feedback=[]
            if a.feedback_repeat:
                if handle is None or not hasattr(handle,'feedback_synthetic'):
                    raise RuntimeError('--feedback-repeat requires plugin.feedback_synthetic')
                if hasattr(handle,'prepare_synthetic_feedback'):
                    handle.prepare_synthetic_feedback(tokens=server.config.n_action_steps+1,seed=a.seed+1)
                for event_id in range(a.feedback_warmup):
                    handle.feedback_synthetic(lr=a.feedback_lr,event_id=event_id)
                    torch.cuda.synchronize()
                for event_id in range(a.feedback_warmup,a.feedback_warmup+a.feedback_repeat):
                    torch.cuda.synchronize(); t=time.perf_counter()
                    handle.feedback_synthetic(lr=a.feedback_lr,event_id=event_id)
                    torch.cuda.synchronize(); feedback.append((time.perf_counter()-t)*1000)
        result={'status':'ok','checkpoint':a.checkpoint,'plugin':a.plugin,'plugin_args':a.plugin_config,
            'configured_attention':attn,'compile_requested':a.compile,
            'dynamo_limits':dynamo_limits,
            'compile_details':{'entrypoint':'server.sample_actions_fn',
              'entrypoint_wrapped':hasattr(sample_fn,'_torchdynamo_orig_callable'),
              'joint_optimized_module':hasattr(model.qwenvl_with_expert,'_orig_mod'),
              'predict_velocity_requested':bool(getattr(model,'_use_compile_predict_velocity',False)),
              'predict_velocity_compiled_object_created':getattr(model,'_compiled_predict_velocity',None) is not None,
              'dynamo_suppress_errors':bool(torch._dynamo.config.suppress_errors),
              'dynamo_graph_break_counts_processwide':dict(torch._dynamo.utils.counters['graph_break']),
              'dynamo_stats_processwide':dict(torch._dynamo.utils.counters['stats'])},
            'vision_patch':a.vision_patch,
            'moe_implementation_modes':modes,'robby_available':moe.robby_moe_forward is not None,
            'robby_fallback_forbidden':a.require_robby,'flow_steps':a.flow_steps,'batch':1,
            'images':a.images,'image_size':a.image_size,'image_mode':a.image_mode,
            'prompt':a.prompt,'lang_tokens':int(inputs[2].shape[-1]),'pixel_shape':list(inputs[0].shape),
            'state_shape':list(inputs[4].shape),'action_shape':list(noise.shape),'image_sha256':image_hash,
            'noise_sha256':noise_hash,'seed':a.seed,'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
            'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(),
            'model_load_s':model_load_s,'cold_model_ms':cold_ms,'warmup_ms':warm,'warm_model':dist(samples),
            'cold_processor_and_h2d_ms':first_processor_and_h2d_ms,
            'warm_pipeline':dist(pipeline) if pipeline else None,'pipeline_warmup_ms':pipeline_warm,
            'pipeline_dynamo_delta':pipeline_dynamo,'pipeline_diagnostic':pipeline_diagnostic,
            'gpu_ready_inputs_is_inference':expected_input_inference_signature,
            'pipeline_inputs_is_inference':pipeline_input_signatures,
            'comparison':comparison,'self_comparison':self_comparison,
            'peak_allocated_bytes_during_model_samples':peak_alloc,'peak_reserved_bytes_during_model_samples':peak_reserved,
            'phase_sample_instrumented_ms':phases, 'kernel_check':kernel_check,
            'synthetic_feedback':{'latency':dist(feedback),'lr':a.feedback_lr,'warmup_events':a.feedback_warmup,
                'scope':'separate synchronous sequential synthetic latent feedback; same prepared query repeated; not real robot feedback'} if feedback else None,
            'limitations':['synthetic inputs and fixed session; no robot data; optional feedback is separately timed synthetic latent target',
                'model timing uses synchronized host wall time, excludes noise clone and reset',
                'pipeline timing includes CPU image/token processor,H2D,model,D2H; excludes sensor, unnormalization and robot transport',
                'single synchronized phase rollout is instrumentation-perturbed, not an additive timing decomposition',
                'attention backend reported from configuration does not prove GPU kernels used',
                'compile wrappers are not evidence every operation compiled; graph breaks and eager paths may remain',
                'plugin correctness and update/causality require independent verification']}
        Path(a.output).parent.mkdir(parents=True,exist_ok=True)
        Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print(json.dumps(result,indent=2,allow_nan=False))
    finally:
        moe.Qwen2FusedExperts.forward=original_fallback
        if handle is not None and hasattr(handle,'close'): handle.close()

if __name__=='__main__': main()
