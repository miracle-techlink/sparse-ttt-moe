#!/usr/bin/env python3
"""Offline A100 LingBot differentiable-memory reference; never trains a model.

Uses an isolated route-export-patched LingBot checkout and a strictly loaded
checkpoint. Synthetic images/actions/context are the default. An optional
logged numeric feedback tensor is only an observed target; unless the caller
provides a validated trajectory adapter, it is NOT an aligned physical event.

The differentiable reference overrides fused experts with a functional eager
PyTorch equivalent, and uses cached frozen prefix states for feedback. This
changes the execution backend and should not be compared as production speed.
"""
import argparse
import contextlib
import io
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sparse_ttt.integrations.lingbot_e2e_reference import (
    DifferentiableTTT, DifferentiableGDN, PhysicalOutcomeHead, physical_loss,
    inner_update, action_flow_matching_loss,
)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--kind', choices=['ttt','gdn','gdn_native'], default='ttt',
                   help='gdn is linear task-gradient ablation; gdn_native uses gated-delta writes')
    p.add_argument('--layers', default='35')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--flow-steps', type=int, default=10)
    p.add_argument('--eta', type=float, default=.01)
    p.add_argument('--feedback-pt', help='optional tensor of logged observations; unaligned diagnostic only')
    p.add_argument('--rh20t-sample', help='directory with raw RH20T sample.json and two images; diagnostic mapping only')
    p.add_argument('--skip-meta', action='store_true')
    p.add_argument('--skip-timing', action='store_true')
    p.add_argument('--skip-baseline', action='store_true', help='skip same-backend no-sidecar sampling')
    p.add_argument('--test-slow-grads', action='store_true', help='also check action output and selected MoE-gate meta-gradients; prefix stays frozen')
    p.add_argument('--reference-moe', choices=['sparse','all','grouped'], default='sparse',
                   help='sparse loop, experimental all-experts BMM, or stable routing groups; none is production fused MoE')
    p.add_argument('--ttt-read-backend', choices=['gather','dense'], default='gather',
                   help='experimental differentiable TTT read implementation')
    p.add_argument('--paired-moe', action='store_true',
                   help='same-process sparse -> all-experts -> sparse A/B/A after regular timing')
    p.add_argument('--paired-moe-candidate', choices=['all','grouped'], default='all')
    p.add_argument('--check-action-e2e', action='store_true',
                   help='separate true same-task flow inner/outer chain diagnostic, labels are not necessarily expert')
    a=p.parse_args()
    a.layers=tuple(int(i) for i in a.layers.split(','))
    if not a.layers or a.warmup<0 or a.repeat<1 or a.flow_steps<1 or not math.isfinite(a.eta) or a.eta<0:
        p.error('invalid layers, repeat, warmup, steps or eta')
    if a.feedback_pt and a.rh20t_sample:
        p.error('--feedback-pt and --rh20t-sample are mutually exclusive')
    if a.paired_moe and (a.kind!='ttt' or a.skip_timing or a.reference_moe!='sparse'):
        p.error('--paired-moe requires kind=ttt, timing enabled and reference-moe=sparse')
    if a.check_action_e2e and a.kind!='ttt':
        p.error('--check-action-e2e currently supports kind=ttt only')
    return a


def percentiles(samples):
    s=sorted(samples)
    def q(v):
        k=(len(s)-1)*v; i=int(k); j=min(i+1,len(s)-1)
        return s[i]+(s[j]-s[i])*(k-i)
    return {'n':len(s), 'p50_ms':statistics.median(s), 'p95_ms':q(.95), 'samples_ms':samples}


def use_eager_fused_reference(moe, mode='sparse', finite_weights_validated=False):
    """Replace fused expert computation with differentiable sparse PyTorch.

    Fixes the chosen routes, retains gradients through gates and hidden states,
    and leaves original checkpoint expert tensors and MoE shared branch intact.
    """
    original_forward=moe.Qwen2FusedExperts.forward
    original_robby=moe.robby_moe_forward
    def reference(self, module, num_experts, routing_weights, selected_experts, hidden_states):
        if mode=='all':
            from moe_all_experts_candidate import all_experts_forward
            return all_experts_forward(self,routing_weights=routing_weights,
                                       selected_experts=selected_experts,hidden_states=hidden_states,
                                       finite_weights_validated=finite_weights_validated)
        if mode=='grouped':
            from moe_grouped_routes_candidate import grouped_routes_forward
            return grouped_routes_forward(self,routing_weights=routing_weights,
                                           selected_experts=selected_experts,hidden_states=hidden_states)
        if mode!='sparse':
            raise ValueError('unknown reference MoE mode')
        # Match upstream moe_gather, which accumulates routed experts in FP32.
        result=torch.zeros_like(hidden_states,dtype=torch.float32)
        for expert in range(num_experts):
            locations=(selected_experts == expert).nonzero(as_tuple=False)
            if locations.numel()==0:
                continue
            rows, slots=locations.unbind(dim=1)
            x=hidden_states.index_select(0,rows)
            gate=F.linear(x,self.gate_proj[expert])
            up=F.linear(x,self.up_proj[expert])
            # Match upstream fused_moe ordering: route scale applies before
            # down projection (important for BF16 rounding).
            hidden=F.silu(gate)*up
            hidden=hidden*routing_weights[rows,slots,None].to(hidden.dtype)
            y=F.linear(hidden,self.down_proj[expert])
            result=result.index_add(0,rows,y.float())
        return result.to(hidden_states.dtype)
    moe.Qwen2FusedExperts.forward=reference
    moe.robby_moe_forward=None
    return original_forward, original_robby


def main():
    a=parse_args()
    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as moe
    from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import make_att_2d_masks
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed
    if not torch.cuda.is_available():
        raise RuntimeError('A100 CUDA required; no CPU timing fallback')
    if 'A100' not in torch.cuda.get_device_name():
        raise RuntimeError('benchmark requires A100, got '+torch.cuda.get_device_name())
    torch.set_num_threads(8)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    server=LingbotVLAv2Server(path_to_pi_model=a.checkpoint,robot_norm_path='not-used-for-synthetic',
                              use_bf16=True,use_fp32=False,use_compile=False)
    model=server.vla.model.eval()
    model.config.num_steps=a.flow_steps
    for p in model.parameters():
        p.requires_grad_(False)
    slow_names=[]; slow_tensors=[]
    if a.test_slow_grads:
        # Small, explicit subset only: we do not claim all-backbone training.
        model.action_out_proj.weight.requires_grad_(True)
        slow_names.append('action_out_proj.weight'); slow_tensors.append(model.action_out_proj.weight)
        blocks=[m for m in model.modules() if isinstance(m,moe.Qwen2TokenMoeBlock)]
        for layer in a.layers:
            blocks[layer].gate.weight.requires_grad_(True)
            slow_names.append(f'action_moe.{layer}.gate.weight'); slow_tensors.append(blocks[layer].gate.weight)
    patches=[m for m in model.modules() if isinstance(m,Qwen3VLVisionPatchEmbed)]
    if len(patches)!=1:
        raise RuntimeError('expected one Qwen3 visual patch embed')
    import types
    def linear_patch(self,x):
        w=self.proj.weight
        return F.linear(x.view(-1,self.in_channels*self.temporal_patch_size*self.patch_size*self.patch_size).to(w.dtype),
                        w.view(self.embed_dim,-1),self.proj.bias)
    patches[0].forward=types.MethodType(linear_patch,patches[0])
    use_eager_fused_reference(moe,a.reference_moe)
    if a.reference_moe=='all' or (a.paired_moe and a.paired_moe_candidate=='all'):
        # Outside timed regions. Frozen experts must remain identical during
        # measurement; gate parameters do not belong to these expert tensors.
        from moe_all_experts_candidate import validate_finite_weights
        frozen_experts=[m for m in model.modules() if isinstance(m,moe.Qwen2FusedExperts)]
        if not frozen_experts:
            raise RuntimeError('no fused-stored experts found for finite preflight')
        for ex in frozen_experts:
            if any(p.requires_grad for p in (ex.gate_proj,ex.up_proj,ex.down_proj)):
                raise RuntimeError('all-expert prevalidated path requires frozen expert weights')
            validate_finite_weights(ex)
        use_eager_fused_reference(moe,a.reference_moe,finite_weights_validated=True)

    raw_sample=None
    if a.rh20t_sample:
        directory=Path(a.rh20t_sample)
        raw_sample=json.loads((directory/'sample.json').read_text())
        imgs=[Image.open(directory/'primary_000100.png').convert('RGB').resize((224,224)),
              Image.open(directory/'wrist_000100.png').convert('RGB').resize((224,224)),
              Image.fromarray(np.zeros((224,224,3),dtype=np.uint8))]
    else:
        imgs=[Image.fromarray(np.zeros((224,224,3),dtype=np.uint8)) for _ in range(3)]
    img=server.processor.image_processor(images=imgs,return_tensors='pt')
    txt=server.processor.tokenizer('pick up the object',return_tensors='pt')
    pixels=img['pixel_values'].reshape(1,3,-1,img['pixel_values'].shape[-1]).to('cuda',dtype=torch.bfloat16)
    grid=img['image_grid_thw'].reshape(1,3,3).to('cuda')
    imgmask=torch.ones((1,3),dtype=torch.bool,device='cuda')
    if raw_sample is not None:
        imgmask[0,2]=False
    tokens=txt['input_ids'].to('cuda'); token_mask=txt['attention_mask'].to('cuda').bool()
    obs=torch.zeros((1,server.config.max_state_dim),dtype=torch.bfloat16,device='cuda')
    action=torch.randn((1,server.config.n_action_steps,server.config.max_action_dim),
                       dtype=torch.bfloat16,device='cuda')*.05
    feedback_dim=7
    if raw_sample is not None:
        first,second=raw_sample['rows']
        if len(first['state'])!=7 or len(first['action'])!=7 or len(second['state'])!=7:
            raise ValueError('RH20T diagnostic requires 7-dimensional raw fields')
        # Intentional, disclosed OOD test adapter, NOT the model's validated
        # 55-D action/state mapping. Unknown future actions remain zero padded.
        obs.zero_(); obs[0,:7]=torch.tensor(first['state'],device='cuda',dtype=obs.dtype)
        action.zero_(); action[0,0,:7]=torch.tensor(first['action'],device='cuda',dtype=action.dtype)
        vec=torch.tensor(second['state'],dtype=torch.float32)
        feedback_kind=('RH20T frame100 real images/raw state and relabelled action, frame101 raw state; '
                       'diagnostic raw-first-7 padding, one missing camera, no checkpoint normalization; '
                       'action not verified executed and timestamp alignment not verified')
    elif a.feedback_pt:
        data=torch.load(a.feedback_pt,map_location='cpu',weights_only=True)
        if not isinstance(data,torch.Tensor):
            raise ValueError('--feedback-pt must contain one tensor')
        vec=data.flatten().float()
        if vec.numel()!=feedback_dim or not bool(torch.isfinite(vec).all()):
            raise ValueError('feedback tensor must contain seven finite numbers')
        feedback_kind='logged feedback values; synthetic image/action/context, NOT aligned event'
    else:
        vec=torch.linspace(-.05,.05,feedback_dim)
        feedback_kind='synthetic feedback and synthetic event'
    target=vec.to('cuda')[None,None,:].expand(1,action.shape[1],-1).contiguous()
    target_mask=torch.ones_like(target,dtype=torch.bool)
    if raw_sample is not None:
        target_mask.zero_()
        target_mask[:,0,:]=True
    elif a.feedback_pt:
        # A single observed state is NOT feedback for all action timesteps.
        target_mask.zero_()
        target_mask[:,-1,:]=True
    inputs=(pixels,imgmask,tokens,token_mask,obs)

    with torch.no_grad():
        emb,pm,am,pos,visual,deep=model.embed_prefix(pixels,imgmask,tokens,token_mask,image_grid_thw=grid)
        mask=make_att_2d_masks(pm,am)
        _,cache,_=model.qwenvl_with_expert.forward(attention_mask=mask,position_ids=pos,
            vlm_position_ids=pos,past_key_values=None,inputs_embeds=[emb,None],
            use_cache=model.config.use_cache,fill_kv_cache=True,visual_pos_masks=visual,
            deepstack_visual_embeds=deep)
    noise=torch.randn_like(action)
    def synced(fn):
        torch.cuda.synchronize(); start=time.perf_counter(); result=fn(); torch.cuda.synchronize()
        return result,1000*(time.perf_counter()-start)
    baseline=None
    if not a.skip_timing and not a.skip_baseline:
        def sample_baseline():
            with torch.no_grad(),contextlib.redirect_stdout(io.StringIO()):
                return model.sample_actions(*inputs,noise=noise.clone(),image_grid_thw=grid)
        for i in range(a.warmup):
            sample_baseline()
        base=[]
        for i in range(a.repeat):
            _,dt=synced(sample_baseline); base.append(dt)
            print(f'baseline {i+1}: sample={dt:.3f}',flush=True)
        baseline=percentiles(base)
    head=PhysicalOutcomeHead(action.shape[-1],feedback_dim,device='cuda')
    eta_tensor=torch.tensor(a.eta,dtype=torch.float32,device='cuda',requires_grad=True)
    cls=DifferentiableTTT if a.kind=='ttt' else DifferentiableGDN
    side_kwargs=dict(layers=a.layers,batch=1,d=128,h=256,scale=.1,seed=123)
    if a.kind=='ttt':
        side_kwargs['read_backend']=a.ttt_read_backend
    side=cls(model,**side_kwargs)
    state=side.initial_state()
    writer=None
    if a.kind=='gdn_native':
        from lingbot_native_gdn_helper import NativeGDNWriter
        writer=NativeGDNWriter(a.layers,d=128,h=256,experts=32,feedback_dim=feedback_dim,
                               device='cuda',seed=a.seed+37)
    def velocity(bound, act, tau):
        with side.use_state(bound):
            return model.predict_velocity(obs,pm,cache,act,tau,prefix_position_ids=pos)
    def feedback_update(bound, create_graph):
        if writer is not None:
            # Reference native GDN writes direct from the same event; it does
            # not optimize the endpoint physical-loss gradient.
            writer.reset_sequence()
            with torch.set_grad_enabled(create_graph),side.capture_native_events() as events:
                vel=velocity(bound,action,torch.zeros(1,device='cuda',dtype=action.dtype))
            with torch.set_grad_enabled(create_graph):
                updated,writer_ms=writer.timed_write(bound,dict(events),target,target_mask,
                                                    event_id=0,action_offset=1)
            return updated,None,writer_ms
        vel=velocity(bound,action,torch.zeros(1,device='cuda',dtype=action.dtype))
        loss=physical_loss(head,vel,action,target,target_mask)
        updated=inner_update(loss,bound,eta_tensor,create_graph=create_graph)
        return updated,loss,None
    def sample(bound):
        with torch.no_grad(),side.use_state(bound),contextlib.redirect_stdout(io.StringIO()):
            return model.sample_actions(*inputs,noise=noise.clone(),image_grid_thw=grid)
    result={'status':'running','kind':a.kind,'layers':list(a.layers),'seed':a.seed,
            'gpu':torch.cuda.get_device_name(), 'torch':torch.__version__,
            'reference_moe_backend':a.reference_moe,'ttt_read_backend':a.ttt_read_backend if a.kind=='ttt' else None,
            'checkpoint':a.checkpoint,'dtype':'BF16 backbone, FP32 sidecar/physical head',
            'state_elements_per_layer':sum(x.numel() for x in next(iter(state.values()))),
            'flow_steps':a.flow_steps,'input_scope':feedback_kind,
            'rh20t_source':None if raw_sample is None else {'archive':raw_sample['archive'],
                'member':raw_sample['member'],'member_sha256':raw_sample['member_sha256'],
                'nominal_hz':raw_sample['nominal_hz'],'timestamp_source':raw_sample['timestamp_source']},
            'feedback_valid_timesteps':int(target_mask.any(dim=-1).sum().item()),
            'scope':'synthetic CPU image preprocessing excluded; frozen cached vision/language prefix for feedback; eager MoE + eager joint attention; no robot execution',
            'numerical':{},'timing':{'baseline_no_sidecar_sampling':baseline},
            'memory':{'allocated_before_feedback_bytes':torch.cuda.memory_allocated()},'limitations':[
                'not a training run, no checkpoint updates',
                'random sidecar and physical head; no task quality claim',
                'outer future action labels and noise are synthetic; no task success evaluation',
                'RH20T diagnostic pads unknown future action tokens with zero while action attention is bidirectional',
                'cached frozen prefix; original backbone frozen except an explicitly reported optional subset; full slow-parameter meta gradient not covered',
                'eager reference MoE changes inference backend from fused deployment',
                'discrete top-k is piecewise fixed; BF16 rounding and routing boundary affect finite differences',
                'gdn kind is linear state with task-gradient update; gdn_native is a routed gated-delta research reference, not a production GDN kernel']}
    if writer is not None:
        result['native_gdn_projector_slow_parameters']=writer.parameter_count
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    def save():
        Path(a.output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    try:
        torch.cuda.reset_peak_memory_stats()
        print('start inner derivative',flush=True)
        (new,loss,write_only_ms),wall=synced(lambda: feedback_update(state,not a.skip_meta))
        changes={str(k):[float((b-a0).norm().item()) for a0,b in zip(state[k],new[k])] for k in state}
        if (loss is not None and not torch.isfinite(loss)) or not all(torch.isfinite(x).all() for v in new.values() for x in v):
            raise RuntimeError('nonfinite feedback loss or state')
        result['numerical'].update(inner_loss=None if loss is None else float(loss.item()),
                                   initial_feedback_wall_ms=wall,state_delta_norms=changes,
                                   native_gdn_write_only_ms=write_only_ms)
        if a.skip_meta:
            result['numerical']['meta']='skipped'
        else:
            print('start outer meta derivative',flush=True)
            tau=torch.full((1,),.5,device='cuda',dtype=action.dtype)
            eps=torch.randn_like(action); future=torch.randn_like(action)*.05
            x=(1-tau[:,None,None])*future+tau[:,None,None]*eps
            with side.use_state(new):
                pred=model.predict_velocity(obs,pm,cache,x,tau,prefix_position_ids=pos)
            outer=.5*(pred.float()-(eps-future).float()).square().mean()
            targets=[v for i in sorted(state) for v in state[i]]
            side_params=(list(side.down.values())+list(side.up.values())+
                         list(side.gdn_in.values())+list(side.gdn_out.values())+
                         (list(head.parameters())+[eta_tensor] if writer is None else list(writer.parameters()))+
                         slow_tensors)
            grads,meta_ms=synced(lambda: torch.autograd.grad(outer,targets+side_params,allow_unused=False,retain_graph=True))
            if not all(torch.isfinite(x).all() for x in grads):
                raise RuntimeError('nonfinite meta gradient')
            state_grads=grads[:len(targets)]
            u=torch.autograd.grad(outer,[x for k in sorted(new) for x in new[k]],retain_graph=True)
            if writer is None:
                inner_g=torch.autograd.grad(loss,targets,create_graph=True,retain_graph=True)
                hessian_u=torch.autograd.grad(inner_g,targets,grad_outputs=tuple(v.detach() for v in u),retain_graph=False)
                assembled=[v-a.eta*h for v,h in zip(u,hessian_u)]
                eta_expected=-sum((v.detach()*g).sum() for v,g in zip(u,inner_g))
                eta_position=len(targets)+len(side_params)-len(slow_tensors)-1
                eta_error=float((grads[eta_position]-eta_expected).abs().item())
                if eta_error>1e-5:
                    raise RuntimeError('eta meta gradient disagrees with explicit chain rule')
            else:
                assembled=torch.autograd.grad([x for k in sorted(new) for x in new[k]],targets,
                                               grad_outputs=tuple(v.detach() for v in u),retain_graph=False)
                eta_error=None
            errors=[float((g-v).abs().max().item()) for g,v in zip(state_grads,assembled)]
            rel_errors=[float((g-v).norm().item()/max(g.norm().item(),1e-30)) for g,v in zip(state_grads,assembled)]
            if not all(math.isfinite(v) for v in errors):
                raise RuntimeError('nonfinite explicit HVP comparison')
            if max(errors)>1e-5 or max(rel_errors)>1e-3:
                raise RuntimeError('explicit HVP comparison exceeds reference tolerance')
            result['numerical'].update(outer_loss=float(outer.item()),meta_grad_norms=[float(g.norm().item()) for g in state_grads],
                                       side_and_head_grad_norms=[float(g.norm().item()) for g in grads[len(targets):]],
                                       explicit_hvp_max_abs_errors=errors,explicit_hvp_relative_l2_errors=rel_errors,
                                       update_vjp_minus_identity_l2=[float((g-v).norm().item()) for g,v in zip(state_grads,u)],
                                       eta_meta_gradient=None if writer is not None else float(grads[eta_position].item()),eta_meta_abs_error=eta_error,
                                       trainable_backbone_subset=slow_names,
                                       backbone_subset_meta_grad_norms=[float(g.norm().item()) for g in grads[-len(slow_tensors):]] if slow_tensors else [],
                                       meta_backward_ms=meta_ms,
                                       meta_scope='one physical update to initial fast tensors, sidecar/update parameters and optional backbone subset; prefix frozen')
            print('finished outer meta derivative',flush=True)
            # Avoid retaining meta-graph tensors across timed rollout phases.
            del pred,outer,grads,state_grads,u,assembled
            if writer is None:
                del inner_g,hessian_u,eta_expected
        del new,loss
        result['memory']['feedback_and_meta_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
        if a.check_action_e2e:
            print('start separate action-flow inner/outer meta diagnostic',flush=True)
            active_action=torch.ones_like(action,dtype=torch.bool)
            if raw_sample is not None:
                active_action.zero_(); active_action[:,0,:7]=True
            elif a.feedback_pt:
                raise ValueError('unpaired feedback tensor does not supply an action label')
            gen=torch.Generator(device='cuda').manual_seed(a.seed+2741)
            inner_noise=torch.randn(action.shape,device='cuda',dtype=action.dtype,generator=gen)
            outer_noise=torch.randn(action.shape,device='cuda',dtype=action.dtype,generator=gen)
            future_label=torch.randn(action.shape,device='cuda',dtype=action.dtype,generator=gen)*.05
            tau1=torch.full((1,),.4,device='cuda',dtype=action.dtype)
            tau2=torch.full((1,),.6,device='cuda',dtype=action.dtype)
            w_initial=side.initial_state()
            with side.use_state(w_initial):
                action_inner=action_flow_matching_loss(
                    lambda x,t: model.predict_velocity(obs,pm,cache,x,t,prefix_position_ids=pos),
                    action,inner_noise,tau1,mask=active_action,loss_type='fm')
            w_after=inner_update(action_inner,w_initial,eta_tensor,create_graph=True)
            with side.use_state(w_after):
                action_outer=action_flow_matching_loss(
                    lambda x,t: model.predict_velocity(obs,pm,cache,x,t,prefix_position_ids=pos),
                    future_label,outer_noise,tau2,mask=active_action,loss_type='fm')
            act_leaves=[x for k in sorted(w_initial) for x in w_initial[k]]
            act_grads=torch.autograd.grad(action_outer,act_leaves+[eta_tensor],allow_unused=False)
            if not all(torch.isfinite(x).all() for x in act_grads):
                raise RuntimeError('nonfinite action-flow meta gradient')
            result['numerical']['action_e2e_diagnostic']={
                'inner_loss':float(action_inner.item()),'outer_loss':float(action_outer.item()),
                'initial_state_gradient_norms':[float(g.norm().item()) for g in act_grads[:-1]],
                'eta_gradient':float(act_grads[-1].item()),'valid_action_coordinates':int(active_action.sum().item()),
                'scope':'inner uses recorded relabelled action (if RH20T) or synthetic input; future label is synthetic; not expert supervision or task evaluation'}
            del action_inner,action_outer,w_initial,w_after,act_grads
            print('finished separate action-flow meta diagnostic',flush=True)
        if not a.skip_timing:
            torch.cuda.reset_peak_memory_stats()
            # Independent events start with the same detached state. The
            # wrapper creation is timed; no state copy is performed here.
            # Head and input construction remain outside the timers.
            def fresh():
                return {k:tuple(x.detach().requires_grad_() for x in v) for k,v in state.items()}
            def event():
                current=fresh()
                nxt,_,_=feedback_update(current,False)
                return {k:tuple(x.detach() for x in v) for k,v in nxt.items()}
            for i in range(a.warmup):
                nxt=event(); sample(nxt)
            write=[]; plan=[]; combined=[]
            for i in range(a.repeat):
                nxt,dt=synced(event); write.append(dt)
                _,dt=synced(lambda:sample(nxt)); plan.append(dt)
                def both():
                    ns=event()
                    return sample(ns)
                _,dt=synced(both); combined.append(dt)
                print(f'timed {i+1}: update={write[-1]:.3f} sample={plan[-1]:.3f} both={combined[-1]:.3f}',flush=True)
            result['timing'].update(physical_feedback_cached_prefix=percentiles(write),
                                    sampling_after_feedback=percentiles(plan),
                                    feedback_then_sampling=percentiles(combined))
            result['memory']['timed_rollout_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            if a.paired_moe:
                modes=('sparse',a.paired_moe_candidate,'sparse')
                stage_results=[]; observations=[]
                pair_generator=torch.Generator(device='cuda').manual_seed(a.seed+1741)
                pair_noise=torch.randn(action.shape,device='cuda',dtype=action.dtype,generator=pair_generator)
                pair_future=torch.randn(action.shape,device='cuda',dtype=action.dtype,generator=pair_generator)*.05
                pair_tau=torch.full((1,),.5,device='cuda',dtype=action.dtype)
                pair_x=(1-pair_tau[:,None,None])*pair_future+pair_tau[:,None,None]*pair_noise
                def meta_probe():
                    current=fresh()
                    with side.capture_native_events() as captured:
                        updated,inner,_=feedback_update(current,True)
                        routes={str(k):v[1].detach().cpu().clone() for k,v in captured.items()}
                    side.events.clear()
                    pred=velocity(updated,pair_x,pair_tau)
                    outer=.5*(pred.float()-(pair_noise-pair_future).float()).square().mean()
                    leaves=[x for k in sorted(current) for x in current[k]]
                    grad=torch.autograd.grad(outer,leaves,allow_unused=False)
                    return float(inner.detach().item()),float(outer.detach().item()),tuple(x.detach().float().cpu() for x in grad),routes
                for si,mode in enumerate(modes):
                    use_eager_fused_reference(moe,mode,finite_weights_validated=True)
                    for _ in range(a.warmup):
                        sample(event())
                    ws=[]; ss=[]; cs=[]; out=None; snap=None
                    torch.cuda.reset_peak_memory_stats()
                    for i in range(a.repeat):
                        snap,ms=synced(event); ws.append(ms)
                        out,ms=synced(lambda:sample(snap)); ss.append(ms)
                        _,ms=synced(lambda:sample(event())); cs.append(ms)
                        print(f'paired-moe {mode} {i+1}: write={ws[-1]:.3f} sample={ss[-1]:.3f} both={cs[-1]:.3f}',flush=True)
                    inner_value,outer_value,meta,routes=meta_probe()
                    observations.append((out.detach().float().cpu(),
                        {k:tuple(x.detach().float().cpu() for x in v) for k,v in snap.items()},meta,routes))
                    stage_results.append({'stage':si,'mode':mode,'update':percentiles(ws),
                        'sampling':percentiles(ss),'update_plus_sampling':percentiles(cs),
                        'peak_allocated_bytes_including_meta_probe':torch.cuda.max_memory_allocated(),
                        'meta_probe_inner_loss':inner_value,'meta_probe_outer_loss':outer_value})
                initial_cpu={k:tuple(x.detach().float().cpu() for x in v) for k,v in state.items()}
                def comparison(reference,candidate):
                    ra,rs,rg,rr=reference; ca,cs,cg,cr=candidate
                    ad=(ca-ra).reshape(-1)
                    du=torch.cat([(cs[k][j]-rs[k][j]).reshape(-1) for k in rs for j in range(len(rs[k]))])
                    ref_update=torch.cat([(rs[k][j]-initial_cpu[k][j]).reshape(-1) for k in rs for j in range(len(rs[k]))])
                    grad_diff=torch.cat([(x-y).reshape(-1) for x,y in zip(cg,rg)])
                    ref_grad=torch.cat([x.reshape(-1) for x in rg])
                    route_changes={k:int((rr[k]!=cr[k]).sum().item()) for k in rr}
                    return {'action_max_abs':float(ad.abs().max().item()),
                            'action_relative_l2':float(ad.norm().item()/max(ra.norm().item(),1e-30)),
                            'update_difference_norm':float(du.norm().item()),
                            'relative_to_reference_update':float(du.norm().item()/max(ref_update.norm().item(),1e-30)),
                            'meta_gradient_relative_l2':float(grad_diff.norm().item()/max(ref_grad.norm().item(),1e-30)),
                            'meta_gradient_max_abs':float(grad_diff.abs().max().item()),
                            'feedback_route_slot_changes_by_layer':route_changes}
                result['paired_moe']={'stages':stage_results,
                    'candidate_vs_first_sparse':comparison(observations[0],observations[1]),
                    'second_sparse_vs_first_sparse':comparison(observations[0],observations[2]),
                    'method':'same process, frozen expert weights, same checkpoint/inputs/noise/state; sparse->candidate->sparse; samples not random-interleaved; route/meta probe excluded from latency',
                    'limitations':['single diagnostic trajectory and random untrained sidecar/head; no task-quality guarantee',
                        'all-expert candidate changes BF16 rounding and computes unselected experts',
                        'first/last sparse stages reveal drift but do not identify every source of noise']}
                del observations
                use_eager_fused_reference(moe,'sparse')
            if not a.skip_baseline:
                side.close()
                for i in range(a.warmup):
                    sample_baseline()
                base_after=[]
                for i in range(a.repeat):
                    _,dt=synced(sample_baseline); base_after.append(dt)
                    print(f'baseline after {i+1}: sample={dt:.3f}',flush=True)
                result['timing']['baseline_no_sidecar_after_sampling']=percentiles(base_after)
        result['status']='ok'
        save()
    except Exception as e:
        result['status']='error'; result['error']=f'{type(e).__name__}: {e}'
        save()
        raise
    finally:
        side.close()
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
