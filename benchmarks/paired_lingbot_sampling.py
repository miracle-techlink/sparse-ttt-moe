"""Single-model, bracketed LingBot TTT A/B helper; used by benchmark CLI.

All measurements are synthetic inference only. The installed hook is closed
before the final original-model stage, and compiled wrappers are recreated
*after* every change to hook installation so a precompiled graph cannot be
assumed to include a newly installed hook. CUDA/Python runtime may still graph
break; stages record compile counter changes and an independent read diagnostic.
"""
from collections import Counter
from datetime import datetime, timezone
import contextlib
import io
import json
import math
from pathlib import Path
import time


def compare(a,b,torch,F):
    a=a.float().cpu();b=b.float().cpu(); diff=b-a
    return {'max_abs':diff.abs().max().item(), 'relative_l2':(diff.norm()/a.norm().clamp_min(1e-30)).item(),
            'cosine':F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item(),
            'bitwise_equal':bool(torch.equal(a,b))}



def recreate_sampler(model,server,base_joint,compile_requested,torch):
    """Install wrappers *after* hooks change, never expose a None velocity.

    Dynamically resetting _compiled_predict_velocity to None across an already
    compiled sample_actions continuation can yield a cached resume graph that
    calls None. Constructing the same lazy torch.compile wrapper used upstream
    is behaviorally equivalent after warmup and ensures the pointer is callable
    before the outer sample_actions graph is traced or reused.
    """
    model.qwenvl_with_expert=base_joint
    # torch.compile caches by Python code object, not just wrapper identity.
    # Reset after hook changes so cached graphs cannot silently bypass hooks.
    torch._dynamo.reset()
    if compile_requested:
        model.qwenvl_with_expert=torch.compile(base_joint)
        model._compiled_predict_velocity=torch.compile(
            model.predict_velocity,fullgraph=False,dynamic=False,
            options={'triton.cudagraphs':False})
        server.sample_actions_fn=torch.compile(model.sample_actions)
    else:
        model._compiled_predict_velocity=None
        server.sample_actions_fn=model.sample_actions
    return server.sample_actions_fn


def execute(a,model,server,inputs,grid,noise,attach,dist,torch,F,*,prepare=None,input_signature=None,expected_signature=None):
    base_joint=getattr(model.qwenvl_with_expert,'_orig_mod',model.qwenvl_with_expert)
    event_stages=[]; output={}; handle=None; candidate_scale=float(a.plugin_config.get('scale',0.1))
    if not math.isfinite(candidate_scale) or candidate_scale==0:
        raise ValueError('paired benchmark needs finite, nonzero plugin scale')
    def counter():
        c=torch._dynamo.utils.counters
        return {name:dict(c[name]) for name in ('stats','graph_break')}
    def delta(before,after):
        return {section:{k:after[section].get(k,0)-before[section].get(k,0)
                         for k in set(before[section])|set(after[section])
                         if after[section].get(k,0)!=before[section].get(k,0)}
                for section in before}
    def rewrap():
        # The hook set exists *before* new wrappers are constructed.
        return recreate_sampler(model,server,base_joint,a.compile,torch)
    def run(fn):
        local_noise=noise.clone(); torch.cuda.synchronize(); before=counter(); t=time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            result=fn(*inputs,noise=local_noise,image_grid_thw=grid)
        torch.cuda.synchronize(); elapsed=(time.perf_counter()-t)*1000; after=counter()
        if result.shape!=noise.shape or not bool(torch.isfinite(result).all()):
            raise RuntimeError('paired model output shape/finite check failed')
        return result,elapsed,delta(before,after)
    def pipeline_stage(name,fn):
        if prepare is None or input_signature is None or expected_signature is None:
            raise RuntimeError('paired pipeline requires processor and input signature checks')
        warm=[];samples=[];changes=[];signatures=[];start=None;end=None
        for i in range(a.pipeline_warmup+a.pipeline_repeat):
            if i==a.pipeline_warmup:start=datetime.now(timezone.utc).isoformat()
            local_noise=noise.clone();torch.cuda.synchronize();before=counter(); t=time.perf_counter()
            gpu_inputs,gpu_grid=prepare()
            with contextlib.redirect_stdout(io.StringIO()):
                result=fn(*gpu_inputs,noise=local_noise,image_grid_thw=gpu_grid)
            cpu_result=result.cpu();torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000;after=counter()
            signature=input_signature(gpu_inputs,gpu_grid)
            if signature!=expected_signature:
                raise RuntimeError(f'paired pipeline input is_inference mismatch {signature} vs {expected_signature}')
            if cpu_result.shape!=noise.shape or not bool(torch.isfinite(cpu_result).all()):
                raise RuntimeError('paired pipeline output shape/finite check failed')
            is_warm=i<a.pipeline_warmup
            (warm if is_warm else samples).append(elapsed)
            signatures.append(signature)
            changes.append({'iteration':i,'warmup':is_warm,'delta':delta(before,after)})
            print(f'{datetime.now(timezone.utc).isoformat()} paired_pipeline {name} {i+1}: {elapsed:.3f}ms warmup={is_warm} graph_delta={changes[-1]["delta"]["stats"].get("unique_graphs",0)}',flush=True)
        end=datetime.now(timezone.utc).isoformat()
        n_graphs=sum(c['delta']['stats'].get('unique_graphs',0) for c in changes if not c['warmup'])
        return {'warmup_ms':warm,'timing':dist(samples),'sampling_start_utc':start,'sampling_end_utc':end,
                'dynamo_delta':changes,'unique_graphs_during_samples':n_graphs,
                'timings_graph_stable':n_graphs==0,'input_is_inference':signatures,
                'scope':'CPU synthetic image/token processor + H2D + model sampling + D2H; noise clone outside timer; no sensors, denormalization or robot transport'}
    def stage(name,fn):
        warmup_start=datetime.now(timezone.utc).isoformat()
        warm=[]; stable=0; all_warm_changes=[]
        # Require graph count to remain unchanged for consecutive warmups after
        # at least a.warmup. A graph break may remain by design; we record it.
        for _ in range(a.paired_max_warmup):
            _,ms,change=run(fn);warm.append(ms);all_warm_changes.append(change)
            stable=stable+1 if change['stats'].get('unique_graphs',0)==0 else 0
            if len(warm)>=a.warmup and stable>=a.paired_stable_warmups: break
        is_stable=len(warm)>=a.warmup and stable>=a.paired_stable_warmups
        if not is_stable: raise RuntimeError(f'{name} did not reach stable graph count after {len(warm)} warmups')
        samples=[]; changes=[]; out=None
        sampling_start=datetime.now(timezone.utc).isoformat()
        for i in range(a.repeat):
            out,ms,change=run(fn);samples.append(ms);changes.append(change)
            print(f'{datetime.now(timezone.utc).isoformat()} paired {name} {i+1}/{a.repeat}: {ms:.3f}ms graph_delta={change["stats"].get("unique_graphs",0)}',flush=True)
        fresh_graphs=sum(c['stats'].get('unique_graphs',0) for c in changes)
        sampling_end=datetime.now(timezone.utc).isoformat()
        stage_result={'name':name,'warmup_start_utc':warmup_start,'sampling_start_utc':sampling_start,
                      'sampling_end_utc':sampling_end,'warmup_ms':warm,'warmup_dynamo_delta':all_warm_changes,
                      'stable_graph_warmups':stable,'timing':dist(samples),'sample_dynamo_delta':changes,
                      'unique_graphs_during_samples':fresh_graphs,'timings_graph_stable':fresh_graphs==0}
        if getattr(a,'paired_pipeline',False) and name!='plugin_installed_scale_zero':
            stage_result['pipeline']=pipeline_stage(name,fn)
        event_stages.append(stage_result)
        return out.detach().float().cpu()
    try:
        with torch.inference_mode():
            sample_fn=rewrap()
            baseline=stage('baseline_no_hook_before',sample_fn)
            # Fixed-input A/A variation is measured outside timed samples.
            baseline_aa,_,_=run(sample_fn)
            output['baseline_aa']=compare(baseline,baseline_aa,torch,F)
            model.qwenvl_with_expert=base_joint
            handle=attach(model)
            if not hasattr(handle,'scale') or not hasattr(handle,'close'):
                raise RuntimeError('paired plugin handle must expose scale and close')
            handle.scale=0.0
            sample_fn=rewrap()
            zero=stage('plugin_installed_scale_zero',sample_fn)
            output['zero_vs_baseline']=compare(baseline,zero,torch,F)
            handle.scale=candidate_scale
            # Diagnostic is separate from latency: force Python tracking to
            # ensure installed hooks actually execute under deployed wrappers.
            if not hasattr(handle,'track_reads') or not hasattr(handle,'read_calls'):
                raise RuntimeError('plugin must support track_reads and read_calls for paired diagnostic')
            handle.track_reads=True
            for k in handle.read_calls: handle.read_calls[k]=0
            sample_fn=rewrap()
            diag,diagnostic_ms,diagnostic_delta=run(sample_fn)
            counts={str(k):int(v) for k,v in handle.read_calls.items()}
            output['read_diagnostic']={'counts':counts,'expected_each':a.flow_steps,'instrumented_ms':diagnostic_ms,
                                       'dynamo_delta':diagnostic_delta,'note':'instrumented separately; excluded from latency'}
            if any(v!=a.flow_steps for v in counts.values()):
                raise RuntimeError(f'compiled hook read counts mismatch; expected {a.flow_steps} per layer, got {counts}')
            handle.track_reads=False
            sample_fn=rewrap()
            nonzero=stage('plugin_nonzero',sample_fn)
            output['nonzero_vs_baseline']=compare(baseline,nonzero,torch,F)
            # Test the *same compiled, track_reads=False path* used for the
            # timed nonzero stage. Rebind same-shaped, deliberately different
            # state banks; compare signal against its own fixed-input A/A
            # noise. This diagnostic is separate from latency and synthetic
            # amplification is not a physical or trained state.
            if not hasattr(handle,'banks') or not handle.banks:
                raise RuntimeError('state-visibility diagnostic requires at least one fast-state bank')
            saved_banks=handle.banks
            try:
                aa_ref,_,_=run(sample_fn)
                aa_samples=[compare(aa_ref,run(sample_fn)[0],torch,F) for _ in range(5)]
                aa_stats=max(aa_samples,key=lambda value:value['relative_l2'])
                handle.banks={layer:type(bank)(torch.zeros_like(bank.w1),torch.zeros_like(bank.w2),bank.last_event)
                              for layer,bank in saved_banks.items()}
                zero_state,zero_ms,zero_delta=run(sample_fn)
                handle.banks={layer:type(bank)(bank.w1*50.0,bank.w2*50.0,bank.last_event)
                              for layer,bank in saved_banks.items()}
                amplified_state,amp_ms,amp_delta=run(sample_fn)
                signal_stats=compare(zero_state,amplified_state,torch,F)
                observed=(signal_stats['relative_l2']>max(3*aa_stats['relative_l2'],1e-4))
                output['state_visibility_diagnostic']={'baseline_aa_max':aa_stats,'baseline_aa_samples':aa_samples,
                    'bank_amplification':50.0,'zero_vs_amplified':signal_stats,
                    'relative_signal_exceeds_3x_aa':observed,'zero_ms_instrumented':zero_ms,
                    'amplified_ms_instrumented':amp_ms,'zero_dynamo_delta':zero_delta,'amplified_dynamo_delta':amp_delta,
                    'note':'same track_reads=False compiled path as timed stage, artificial 50x bank rebinding, compared with maximum of five A/A differences; not task quality'}
                if not observed:
                    raise RuntimeError('compiled TTT state visibility not distinguishable from A/A noise')
            finally:
                handle.banks=saved_banks
            if a.feedback_repeat:
                if not hasattr(handle,'prepare_synthetic_feedback') or not hasattr(handle,'feedback_synthetic'):
                    raise RuntimeError('paired plugin lacks explicit synthetic feedback interface')
                handle.prepare_synthetic_feedback(tokens=server.config.n_action_steps+1,seed=a.seed+1)
                # Baseline control for inherent nondeterminism immediately before feedback.
                pre1,_,_=run(sample_fn); pre2,_,_=run(sample_fn)
                feedback=[]; feedback_and_sample=[]; update_changes=[]; state_deltas=[]; post=None
                warmup_records=[]; sample_records=[]
                warmup_count=getattr(a,'feedback_warmup',0)
                for event_id in range(warmup_count+a.feedback_repeat):
                    is_warmup=event_id<warmup_count
                    local_noise=noise.clone(); torch.cuda.synchronize()
                    # Clone before timing: this detects in-place as well as functional state updates.
                    old_banks={layer:(bank.w1.clone(),bank.w2.clone()) for layer,bank in handle.banks.items()}
                    torch.cuda.synchronize(); snapshot=counter(); t=time.perf_counter()
                    handle.feedback_synthetic(lr=a.feedback_lr,event_id=event_id)
                    torch.cuda.synchronize(); update_end=time.perf_counter()
                    with contextlib.redirect_stdout(io.StringIO()):
                        post=sample_fn(*inputs,noise=local_noise,image_grid_thw=grid)
                    torch.cuda.synchronize(); end=time.perf_counter()
                    changes=delta(snapshot,counter())
                    deltas={str(layer):{
                       'w1_l2':torch.linalg.vector_norm(handle.banks[layer].w1-w1).item(),
                       'w2_l2':torch.linalg.vector_norm(handle.banks[layer].w2-w2).item()}
                       for layer,(w1,w2) in old_banks.items()}
                    if any(not math.isfinite(v[k]) for v in deltas.values() for k in ('w1_l2','w2_l2')):
                        raise RuntimeError('synthetic feedback produced non-finite bank delta')
                    if not all(v['w1_l2']>0 or v['w2_l2']>0 for v in deltas.values()):
                        raise RuntimeError('synthetic feedback did not update every bank')
                    if not bool(torch.isfinite(post).all()): raise RuntimeError('non-finite post-feedback output')
                    record={'event_id':event_id,'update_ms':(update_end-t)*1000,
                            'feedback_and_sample_ms':(end-t)*1000,'dynamo_delta':changes,
                            'state_delta_l2_by_layer':deltas}
                    if is_warmup:
                        warmup_records.append(record)
                    else:
                        # A measured graph creation indicates recompilation leaked into the sample.
                        if warmup_count and changes.get('stats',{}).get('unique_graphs',0):
                            raise RuntimeError('feedback measured sample triggered a new Dynamo graph; increase feedback warmup')
                        sample_records.append(record)
                        feedback.append(record['update_ms']); feedback_and_sample.append(record['feedback_and_sample_ms'])
                        update_changes.append(changes); state_deltas.append(deltas)
                output['synthetic_feedback']={'updates':dist(feedback),
                     'feedback_then_full_sampling':dist(feedback_and_sample),'lr':a.feedback_lr,
                     'warmup_count':warmup_count,'warmup_events':warmup_records,'samples':sample_records,
                     'baseline_aa_before_feedback':compare(pre1,pre2,torch,F),
                     'post_vs_pre_output':compare(pre2,post,torch,F),'feedback_and_sampling_dynamo_delta':update_changes,
                     'state_delta_l2_by_event_layer':state_deltas,
                     'note':'sequential synchronous synthetic feedback then sampling; warmups advance session state; same prepared query; zero new Dynamo graphs does not rule out other compilation; output difference does not establish task quality'}
            handle.close();handle=None
            model.qwenvl_with_expert=base_joint
            sample_fn=rewrap()
            after=stage('baseline_no_hook_after',sample_fn)
            output['baseline_after_vs_before']=compare(baseline,after,torch,F)
    except Exception as exc:
        # Preserve completed stages and failing diagnostic for audit, but do
        # not label a failed paired test as valid benchmark output.
        partial={'status':'error','error_type':type(exc).__name__,'error':str(exc),
                 'stages':event_stages,'diagnostics':output}
        if getattr(a,'output',None):
            path=Path(str(a.output)+'.partial.json');path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(partial,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        raise
    finally:
        if handle is not None: handle.close()
    output['stages']=event_stages
    output['method']='same model and fixed input; no-hook -> attached zero scale -> attached nonzero -> removed hook; Dynamo caches reset and compiled wrappers recreated after hook installation/removal and diagnostic tracking changes'
    output['limitations']=['profile does not evaluate pretrained action quality; TTT projection and fast weights are random',
       'read diagnostic enables Python tracking separately; timed paths have tracking disabled',
       'zero-scale stage short-circuits TTT read and is not a full computation-cost estimate',
       'artificial amplified state rebinding is not proof the specific feedback update has task-level effect',
       'per-sample Dynamo counters cover process-wide events and may not detect every backend fallback']
    return output
