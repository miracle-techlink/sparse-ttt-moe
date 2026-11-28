#!/usr/bin/env python3
"""Numerical differential tests for SparseTTTLayer; no training or timing claims."""
import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sparse_ttt.layers.sparse_ttt_moe import SparseTTTLayer


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--backend', choices=['eager', 'emulated', 'tilelang', 'eager_analytic', 'emulated_analytic', 'tilelang_analytic', 'eager_native', 'emulated_native', 'tilelang_native'], default='eager')
    p.add_argument('--dtype', choices=['float64', 'float32', 'float16', 'bfloat16'], default='float64')
    p.add_argument('--compute-dtype', choices=['none', 'float64', 'float32', 'float16', 'bfloat16'], default='none',
                   help='Expert BMM dtype only; model/fast-state dtype stays --dtype')
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--experts', type=int, default=4)
    p.add_argument('--topk', type=int, default=2)
    p.add_argument('--width', type=int, default=8)
    p.add_argument('--hidden', type=int, default=16)
    p.add_argument('--sensor-dim', type=int, default=3)
    p.add_argument('--flow-steps', type=int, default=2)
    p.add_argument('--events', type=int, default=2, help='Sequential causal events in the exact meta graph')
    p.add_argument('--min-route-margin', type=float, default=0.0,
                   help='Minimum exclusive top-k boundary margin; ties are invalid, k=E has no boundary')
    p.add_argument('--check-meta-hvp',action='store_true',
                   help='Also exercise second derivatives of the outer objective (experimental CUDA candidates)')
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--atol', type=float, default=5e-3,
                   help='Candidate-vs-same-dtype eager absolute tolerance; set for target workload')
    p.add_argument('--rtol', type=float, default=1e-2,
                   help='Candidate-vs-same-dtype eager relative tolerance; set for target workload')
    p.add_argument('--grad-max-rel-l2', type=float, default=0.10,
                   help='Gradient/HVP norm-aware maximum relative L2; workload-specific, not universal')
    p.add_argument('--grad-min-cos', type=float, default=0.98,
                   help='Gradient/HVP minimum cosine when reference and candidate norms are meaningful')
    p.add_argument('--grad-norm-floor', type=float, default=1e-6,
                   help='Below this reference norm, use max-absolute tolerance instead of relative L2/cosine')
    p.add_argument('--fd-atol', type=float, default=1e-7, help='FP64 directional finite difference absolute threshold')
    p.add_argument('--fd-rtol', type=float, default=1e-4, help='FP64 directional finite difference relative threshold')
    p.add_argument('--output', default=None, help='JSON report path; stdout only if omitted')
    a = p.parse_args()
    if min(a.batch, a.experts, a.topk, a.width, a.hidden, a.sensor_dim, a.flow_steps, a.events) < 1 or a.topk > a.experts:
        p.error('positive dimensions required; topk must not exceed experts')
    if min(a.atol, a.rtol, a.grad_max_rel_l2, a.grad_norm_floor, a.fd_atol, a.fd_rtol, a.min_route_margin) < 0 or not -1 <= a.grad_min_cos <= 1:
        p.error('tolerances must be nonnegative')
    return a


def environment(device):
    try:
        version = importlib.metadata.version('tilelang')
    except importlib.metadata.PackageNotFoundError:
        version = None
    info = {'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'tilelang': version, 'device': str(device), 'gpu': None,
            'compute_capability': None, 'gpu_total_bytes': None,
            'driver': None, 'is_a100_name_and_sm80': False}
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        cap = (props.major, props.minor)
        info.update(gpu=props.name, compute_capability=list(cap), gpu_total_bytes=props.total_memory,
                    is_a100_name_and_sm80='A100' in props.name.upper() and cap == (8, 0))
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                    capture_output=True, text=True, check=True, timeout=5)
            info['driver'] = result.stdout.strip().splitlines()[0]
        except (FileNotFoundError, subprocess.SubprocessError, IndexError):
            pass
    return info


def comparison(gold, actual, atol, rtol, *, grad=False, grad_max_rel_l2=0.10, grad_min_cos=0.98, grad_norm_floor=1e-6):
    if (gold is None) != (actual is None):
        return {'passed': False, 'reason': 'gradient availability differs'}
    if gold is None:
        return {'passed': True, 'both_none': True}
    a, b = gold.detach().double().cpu(), actual.detach().double().cpu()
    if a.shape != b.shape:
        return {'passed': False, 'reason': f'shape mismatch {list(a.shape)} != {list(b.shape)}'}
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {'passed': False, 'reason': 'nonfinite values'}
    diff = (a-b).reshape(-1)
    norm_a = torch.linalg.vector_norm(a.reshape(-1)).item()
    norm_b = torch.linalg.vector_norm(b.reshape(-1)).item()
    cosine = None if min(norm_a, norm_b) < 1e-20 else torch.dot(a.reshape(-1), b.reshape(-1)).item() / (norm_a * norm_b)
    max_absolute = diff.abs().max().item()
    relative_l2 = torch.linalg.vector_norm(diff).item() / max(norm_a, 1e-30)
    elementwise = bool(torch.allclose(a,b,atol=atol,rtol=rtol))
    checks = {'elementwise': elementwise}
    if grad:
        if norm_a < grad_norm_floor:
            checks['near_zero_reference_max_absolute'] = max_absolute <= atol
        else:
            checks['relative_l2'] = relative_l2 <= grad_max_rel_l2
            checks['cosine'] = cosine is not None and cosine >= grad_min_cos
    return {'passed': all(checks.values()), 'checks':checks,
            'max_absolute': max_absolute, 'relative_l2': relative_l2,
            'reference_l2': norm_a, 'candidate_l2': norm_b, 'cosine': cosine}


def make_model(a, device, dtype, backend, compute_dtype):
    return SparseTTTLayer(width=a.width, hidden=a.hidden, experts=a.experts, topk=a.topk,
                          sensor_dim=a.sensor_dim, lr=0.05, backend=backend,
                          compute_dtype=compute_dtype).to(device=device, dtype=dtype)


def make_input(a, device, dtype):
    gen = torch.Generator().manual_seed(a.seed + 1)
    def rand(*size):
        return torch.randn(*size, generator=gen, dtype=torch.float64).to(device=device, dtype=dtype)
    context = torch.zeros((a.batch, a.width), device=device, dtype=dtype)
    for b in range(a.batch):
        context[b, b % a.width] = 3
    return {'context': context, 'action': rand(a.batch, a.width),
            'outcome': rand(a.batch, a.sensor_dim), 'noise': rand(a.batch, a.width),
            'action_target': rand(a.batch, a.width),
            'active': torch.ones(a.batch, dtype=torch.bool, device=device)}


def force_stable_router(model):
    # Deterministic, well-separated routes; top-k boundaries tested separately.
    with torch.no_grad():
        model.router.weight.zero_()
        for e in range(model.experts):
            model.router.weight[e, e % model.width] = 1
        model.router.bias.copy_(torch.linspace(0, 0.2, model.experts, device=model.router.bias.device,
                                              dtype=model.router.bias.dtype))


def route_margin(model, data, events, required):
    margins=[]
    with torch.no_grad():
        # Include every write route and the final action read route.
        for event in range(events + 1):
            scores = model.router_logits(data['context'] + event * 0.01)
            if not torch.isfinite(scores).all():
                return {'has_boundary':model.topk != model.experts,
                        'values_per_event_session':None, 'minimum':None,
                        'scope':'event write routes followed by final action read route',
                        'required_exclusive':required, 'valid':False,
                        'reason':'nonfinite actual backend router logits'}
            if model.topk == model.experts:
                continue
            # Select in the model's actual router dtype. The margin is reported
            # after conversion to FP64, not recomputed at higher precision.
            ranked = scores.topk(model.topk+1, dim=-1, sorted=True).values.double()
            gap = ranked[:,model.topk-1] - ranked[:,model.topk]
            margins.append([float(x) for x in gap.cpu()])
    if model.topk == model.experts:
        return {'has_boundary':False, 'values_per_event_session':None,
                'scope':'event write routes and final action read route',
                'minimum':None, 'required_exclusive':required, 'valid':True}
    minimum=min(v for row in margins for v in row)
    return {'has_boundary':True, 'values_per_event_session':margins,
            'scope':'event write routes followed by final action read route',
            'minimum':minimum, 'required_exclusive':required,
            'valid':minimum > required}


def metrics_case(model, data, flow_steps, probes, events, *, check_hvp=True, check_meta_hvp=False):
    state = model.initial_state(data['context'].shape[0])
    before = model.action_flow(data['context'], data['noise'], state, steps=flow_steps, active=data['active'])
    out = {'action_before': before}
    route_history = []
    for event in range(events):
        context = data['context'] + event * 0.01
        action = data['action'] + event * 0.02
        outcome = data['outcome'] - event * 0.03
        pending = model.begin_transition(context, action, state, data['active'])
        route_history.append(pending.indices)
        updated, prediction, losses = model.commit(state, pending, outcome, exact_meta=True)
        # This is the actual derivative, not reconstruction from a rounded update.
        inner = torch.autograd.grad(losses.sum(), (state.w1, state.w2), create_graph=check_hvp, retain_graph=True)
        prefix = f'event{event}:'
        out.update({prefix+'gate':pending.gates, prefix+'physical_prediction':prediction,
                    prefix+'physical_loss':losses, prefix+'state1':updated.w1, prefix+'state2':updated.w2,
                    prefix+'delta1':updated.w1-state.w1, prefix+'delta2':updated.w2-state.w2,
                    prefix+'inner_grad1':inner[0], prefix+'inner_grad2':inner[1]})
        if check_hvp:
            hvp = torch.autograd.grad(inner, (state.w1, state.w2), grad_outputs=probes, retain_graph=True)
            out.update({prefix+'inner_hvp1':hvp[0], prefix+'inner_hvp2':hvp[1]})
        state = updated
    final_context = data['context'] + events * 0.01
    route_history.append(model.route(final_context)[0])
    after = model.action_flow(final_context, data['noise'], state,
                              steps=flow_steps, active=data['active'])
    outer = 0.5 * (after - data['action_target']).square().mean()
    named = list(model.named_parameters())
    names, params = zip(*named)
    # This synthetic objective connects every parameter. Any disconnected
    # parameter is a verification failure, not a successful None/None match.
    grads = torch.autograd.grad(outer, params, allow_unused=False, create_graph=check_meta_hvp)
    out.update({'action_after':after, 'outer_loss':outer})
    out.update({f'outer_grad:{name}': grad for name, grad in zip(names, grads)})
    if check_meta_hvp:
        # Fixed input-independent directions give reproducible per-parameter
        # HVP checks; this is a diagnostic, not exhaustive direction coverage.
        dot=sum((g*torch.ones_like(g)/max(1,g.numel())**0.5).sum() for g in grads)
        higher=torch.autograd.grad(dot,params,allow_unused=False)
        out.update({f'outer_hvp:{name}': value for name,value in zip(names,higher)})
    return torch.stack(route_history), out


def semantic_checks(model, data, flow_steps):
    context, action, outcome, active = (data[x] for x in ('context','action','outcome','active'))
    initial = model.initial_state(context.shape[0])
    empty = torch.zeros_like(active)
    pending = model.begin_transition(context, action, initial, active)
    same, pred, loss = model.commit(initial, pending, torch.full_like(outcome, float('nan')), feedback_valid=empty)
    no_feedback = same is initial and pred is None and bool((loss == 0).all())
    updated, _, _ = model.commit(initial, pending, outcome)
    selected = torch.zeros((context.shape[0], model.experts), dtype=torch.bool, device=context.device)
    selected.scatter_(1, pending.indices, True)
    unselected = torch.equal(updated.w1[~selected], initial.w1[~selected]) and torch.equal(updated.w2[~selected], initial.w2[~selected])
    isolated = None
    if context.shape[0] > 1:
        changed = outcome.clone()
        changed[0] += 3
        alternate, _, _ = model.commit(initial, pending, changed)
        isolated = torch.equal(updated.w1[1:], alternate.w1[1:]) and torch.equal(updated.w2[1:], alternate.w2[1:])
    replay_rejected = False
    try:
        model.commit(updated, pending, outcome)
    except ValueError as exc:
        replay_rejected = 'stale' in str(exc)
    return {'no_feedback_noop': no_feedback, 'unselected_experts_unchanged': unselected,
            'independent_sessions': isolated, 'replay_rejected': replay_rejected,
            'session_isolation_exercised': context.shape[0] > 1}


def finite_difference_check(model, data, flow_steps, direction, events, eps=1e-5):
    def obj():
        state = model.initial_state(data['context'].shape[0])
        for event in range(events):
            pending = model.begin_transition(data['context'] + event * 0.01, data['action'] + event * 0.02,
                                             state, data['active'])
            state, _, _ = model.commit(state, pending, data['outcome'] - event * 0.03, exact_meta=True)
        action = model.action_flow(data['context'] + events * 0.01, data['noise'], state,
                                   steps=flow_steps, active=data['active'])
        return 0.5 * (action - data['action_target']).square().mean()
    analytic, = torch.autograd.grad(obj(), (model.w0_1,))
    direction = direction.to(device=model.w0_1.device, dtype=model.w0_1.dtype)
    dot = (analytic * direction).sum().item()
    with torch.no_grad():
        original = model.w0_1.clone()
        model.w0_1.copy_(original + eps * direction)
    plus = obj().item()
    with torch.no_grad():
        model.w0_1.copy_(original - eps * direction)
    minus = obj().item()
    with torch.no_grad():
        model.w0_1.copy_(original)
    finite = (plus-minus)/(2*eps)
    return {'directional_autograd': dot, 'central_difference': finite,
            'absolute_error': abs(dot-finite),
            'relative_error': abs(dot-finite)/max(abs(finite),1e-20),
            'reference': 'FP64 eager; fixed route away from top-k ties'}


def execute(a):
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no A100 validation was performed')
    if a.backend.startswith('tilelang') and a.device != 'cuda':
        raise RuntimeError('tilelang backend requires CUDA; no silent CPU fallback')
    compute_name = a.dtype if a.compute_dtype == 'none' else a.compute_dtype
    if a.backend.startswith('tilelang') and compute_name not in ('float16','bfloat16'):
        raise RuntimeError('tilelang expert compute must be float16/bfloat16; select --compute-dtype when state is FP32')
    device = torch.device(a.device)
    dtype = getattr(torch,a.dtype)
    compute_dtype = None if a.compute_dtype == 'none' else getattr(torch,a.compute_dtype)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    oracle_backend = ('eager_native' if a.backend.endswith('_native') else
                      'eager_analytic' if a.backend.endswith('_analytic') else 'eager')
    gold = make_model(a,device,dtype,oracle_backend,compute_dtype)
    force_stable_router(gold)
    candidate = make_model(a,device,dtype,a.backend,compute_dtype)
    candidate.load_state_dict(gold.state_dict())
    data=make_input(a,device,dtype)
    # Probe vectors held identical for reference/candidate and high-precision run.
    gen = torch.Generator().manual_seed(a.seed+2)
    p1 = torch.randn((a.batch,a.experts,a.width,a.hidden), generator=gen, dtype=torch.float64).to(device=device,dtype=dtype)
    p2 = torch.randn((a.batch,a.experts,a.hidden,a.width), generator=gen, dtype=torch.float64).to(device=device,dtype=dtype)
    norm = torch.sqrt(p1.float().square().sum() + p2.float().square().sum()).to(dtype)
    probes=(p1/norm,p2/norm)
    # Isolate accumulation error: same already-quantized inputs/parameters, then cast to FP64.
    high=make_model(a,device,torch.float64,oracle_backend,None)
    high.load_state_dict({key:value.detach().double() for key,value in gold.state_dict().items()})
    highdata={key:(val.to(torch.float64) if val.is_floating_point() else val.clone()) for key,val in data.items()}
    highprobes=tuple(p.double() for p in probes)
    margins={'same_dtype_eager':route_margin(gold,data,a.events,a.min_route_margin),
             'candidate':route_margin(candidate,data,a.events,a.min_route_margin),
             'fp64_diagnostic':route_margin(high,highdata,a.events,a.min_route_margin)}
    if not all(x['valid'] for x in margins.values()):
        return {'status':'invalid','purpose':'no differential validation at a routing discontinuity',
                'configuration':vars(a),'environment':environment(device),
                'route_margins':margins,
                'reason':'Nonfinite router logits, or a top-k boundary margin tied or at/below --min-route-margin.'}

    # Higher-order CUDA kernels are experimental; run them explicitly so a
    # default first-order pass cannot be misread as higher-order validation.
    check_meta_hvp = getattr(a,'check_meta_hvp',False)
    check_hvp = check_meta_hvp or a.backend not in ('tilelang_analytic', 'tilelang_native')
    gold_ids, ref=metrics_case(gold,data,a.flow_steps,probes,a.events,check_hvp=check_hvp,check_meta_hvp=check_meta_hvp)
    candidate_ids, actual=metrics_case(candidate,data,a.flow_steps,probes,a.events,check_hvp=check_hvp,check_meta_hvp=check_meta_hvp)
    same_routes=torch.equal(gold_ids,candidate_ids)
    def cmp(key, left, right):
        return comparison(left, right, a.atol, a.rtol, grad=('grad' in key or 'hvp' in key),
                          grad_max_rel_l2=a.grad_max_rel_l2, grad_min_cos=a.grad_min_cos,
                          grad_norm_floor=a.grad_norm_floor)
    same_dtype={key:cmp(key,ref[key],actual[key]) for key in ref}

    high_ids, href=metrics_case(high,highdata,a.flow_steps,highprobes,a.events,check_hvp=check_hvp,check_meta_hvp=check_meta_hvp)
    high_vs={key:cmp(key,href[key],actual[key]) for key in ref}
    # Directional finite difference checks only the gold FP64, not the candidate kernel.
    direction=highprobes[0][0].clone()
    normdir=direction.norm()
    if normdir.item()>0: direction=direction/normdir
    fd=finite_difference_check(high,highdata,a.flow_steps,direction,a.events)
    fd['passed'] = fd['absolute_error'] <= a.fd_atol + a.fd_rtol * max(abs(fd['directional_autograd']), abs(fd['central_difference']))
    semantic=semantic_checks(candidate,data,a.flow_steps)
    failed=[name for name,res in same_dtype.items() if not res['passed']]
    if not same_routes: failed.append('fixed_routes')
    if not torch.equal(gold_ids,high_ids): failed.append('fp64_reference_routes')
    if not fd['passed']: failed.append('fp64_meta_directional_finite_difference')
    failed.extend(name for name,passed in semantic.items()
                  if name != 'session_isolation_exercised' and passed is not None and not passed)
    return {'status':'pass' if not failed else 'fail','failed_checks':failed,
            'purpose':'synthetic sequential-event differential verification, not training or speed',
            'configuration':vars(a),'environment':environment(device),
            'route_margins':margins, 'fixed_route_match':same_routes,
            'candidate_hvp_checked':check_hvp,
            'candidate_meta_hvp_checked':check_meta_hvp,
            'fp64_diagnostic_routes_match':bool(torch.equal(gold_ids,high_ids)),
            'candidate_vs_same_state_and_compute_dtype_eager':same_dtype,
            'candidate_vs_quantized_inputs_full_fp64_compute_diagnostic':high_vs,
            'float64_meta_directional_finite_difference_diagnostic':fd,
            'semantic_checks':semantic,
            'coverage_warnings': (["batch=1: cross-session isolation was not exercised"] if a.batch < 2 else [])
                                 + (["only one event: multi-event meta graph was not exercised"] if a.events < 2 else []),
            'limitations':['finite difference tests FP64 eager, not TileLang kernel directly',
                           'short fixed-route synthetic chain; no route ties, long rollout, distributed or real robot',
                           'diagnostic tolerances must be set and agreed for the actual workload']}


def main():
    a=options()
    torch.set_num_threads(1)
    try:
        result=execute(a)
    except Exception as exc:
        result={'status':'error','configuration':vars(a),'error_type':type(exc).__name__,
                'error':str(exc),'traceback':traceback.format_exc(),
                'warning':'No validation was performed after this failure.'}
    text=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)
    if a.output:
        path=Path(a.output)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(text+'\n',encoding='utf-8')
    print(text)
    return 0 if result['status']=='pass' else (1 if result['status']=='fail' else 2)


if __name__=='__main__':
    sys.exit(main())
