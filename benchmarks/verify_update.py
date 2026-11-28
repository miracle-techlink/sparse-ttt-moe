#!/usr/bin/env python3
"""Check full physical update/VJP; CPU oracle checks or unverified CUDA candidate.

The TileLang adapter is imported lazily and never silently falls back. This
verifies a functional update of already-selected expert slots, not routing,
episode state management, a complete robot policy, or joint training.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from sparse_ttt.ops.sparse_ttt.naive import physical_update

NAMES = ('q', 'w1', 'w2', 'gates', 'head', 'bias', 'lr')


def make_case(device='cpu', dtype=torch.float64, seed=123, valid_mode='mixed',
              *, batch=3, experts=2, width=7, hidden=9, sensor_dim=5):
    torch.manual_seed(seed)
    rand = lambda *s: torch.randn(*s, device=device, dtype=dtype) * 0.2
    b, k, d, h, s = batch, experts, width, hidden, sensor_dim
    if min(b,k,d,h,s) < 1: raise ValueError('all shapes must be positive')
    vals = [rand(b,d), rand(b,k,d,h), rand(b,k,h,d), rand(b,k),
            rand(s,d), rand(s), torch.tensor(0.08, device=device, dtype=dtype)]
    vals = [v.detach().requires_grad_(True) for v in vals]
    target = rand(b,s)
    valid = torch.arange(b,device=device).remainder(2).eq(0)
    if valid_mode == 'all': valid.fill_(True)
    if valid_mode == 'none': valid.fill_(False)
    # Inactive NaN supervision must not contaminate the result.
    target = torch.where(valid[:,None], target, torch.full_like(target, float('nan')))
    return vals, target, valid


def call_reference(vals, target, valid):
    q, w1, w2, gates, head, bias, lr = vals
    return physical_update(q, w1, w2, gates, head, bias, target, valid, lr)


def objective(op, vals, target, valid, probes):
    out = op(vals, target, valid)
    return sum((x * p).sum() for x, p in zip(out, probes))


def probes_for(out):
    gen = torch.Generator(device='cpu').manual_seed(377)
    return [torch.randn(x.shape, generator=gen, dtype=torch.float64).to(x) for x in out]


def calc(op, vals, target, valid, probes):
    out = op(vals, target, valid)
    obj = sum((x * p).sum() for x, p in zip(out, probes))
    grad = torch.autograd.grad(obj, vals, allow_unused=False)
    return out, grad


def directional_fd(vals, target, valid, probes, *, eps=1e-5):
    """Separate fixed-direction FP64 central differences for every input."""
    out = call_reference(vals, target, valid)
    analytic = torch.autograd.grad(sum((x*p).sum() for x,p in zip(out,probes)), vals)
    gen = torch.Generator(device='cpu').manual_seed(541)
    results = {}
    for i, (name, val, grad) in enumerate(zip(NAMES, vals, analytic)):
        direction = torch.randn(val.shape, generator=gen, dtype=torch.float64).to(val)
        direction = direction / direction.norm().clamp_min(1e-30)
        plus = [v.detach().clone() for v in vals]
        minus = [v.detach().clone() for v in vals]
        plus[i] = plus[i] + eps * direction
        minus[i] = minus[i] - eps * direction
        f_plus = objective(call_reference, plus, target, valid, probes)
        f_minus = objective(call_reference, minus, target, valid, probes)
        actual = float((grad * direction).sum())
        finite = float((f_plus - f_minus) / (2 * eps))
        err = abs(actual - finite)
        results[name] = {'autograd':actual, 'finite_difference':finite, 'absolute_error':err,
                         'passed': err <= 1e-7 + 1e-4 * max(abs(actual), abs(finite))}
    return results


def compare(a, b, *, atol=2e-3, rtol=2e-2, relative_l2=0.1, min_cos=0.98):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {'passed':False, 'reason':'shape or finite mismatch'}
    diff = (a-b).reshape(-1)
    na, nb = a.norm().item(), b.norm().item()
    rel = diff.norm().item() / max(na, 1e-30)
    cos = None if min(na, nb) < 1e-12 else torch.dot(a.reshape(-1), b.reshape(-1)).item()/(na*nb)
    maxerr = diff.abs().max().item()
    passed = bool(torch.allclose(a,b,atol=atol,rtol=rtol))
    passed = passed and ((maxerr <= atol) if na < 1e-6 else (rel <= relative_l2 and cos is not None and cos >= min_cos))
    return {'passed': passed, 'max_abs':maxerr, 'relative_l2':rel, 'cosine':cos,
            'reference_norm':na, 'candidate_norm':nb}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('reference','eager','emulated','tilelang'), default='reference')
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--dtype', choices=('float32','float64','bfloat16','float16'), default='float64')
    p.add_argument('--compute-dtype', choices=('none','bfloat16','float16'), default='none',
                   help='Matmul precision only; state remains --dtype')
    p.add_argument('--valid', choices=('mixed','all','none'), default='mixed')
    p.add_argument('--batch',type=int,default=3)
    p.add_argument('--experts',type=int,default=2,help='Number of already-selected experts per session')
    p.add_argument('--width',type=int,default=7)
    p.add_argument('--hidden',type=int,default=9)
    p.add_argument('--sensor-dim',type=int,default=5)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--repeat', type=int, default=30)
    p.add_argument('--output')
    args = p.parse_args()
    result = {'configuration': vars(args)}
    try:
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no GPU test was run')
        if args.device == 'cuda':
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        if args.backend == 'tilelang':
            if args.device != 'cuda': raise ValueError('TileLang requires CUDA; no fallback')
        if args.backend in ('tilelang','eager','emulated'):
            from sparse_ttt.backends.tilelang.physical_update import physical_update_tiled
            compute_dtype = None if args.compute_dtype == 'none' else getattr(torch,args.compute_dtype)
            def tiled(vals,target,valid,backend):
                q,w1,w2,gates,head,bias,lr=vals
                return physical_update_tiled(q,w1,w2,gates,head,bias,target,valid,lr,
                                             backend=backend,compute_dtype=compute_dtype)
            def candidate(vals,target,valid): return tiled(vals,target,valid,args.backend)
            def oracle(vals,target,valid): return tiled(vals,target,valid,'eager')
        else:
            if args.compute_dtype != 'none': raise ValueError('reference backend has no compute-dtype option')
            candidate = call_reference
            oracle = call_reference
        shape = dict(batch=args.batch,experts=args.experts,width=args.width,
                     hidden=args.hidden,sensor_dim=args.sensor_dim)
        vals,target,valid = make_case(args.device,getattr(torch,args.dtype),valid_mode=args.valid,**shape)
        probes = probes_for(oracle(vals,target,valid))
        gold,gold_grad = calc(oracle, vals,target,valid,probes)
        got,got_grad = calc(candidate, vals,target,valid,probes)
        comparisons = {name:compare(a,b) for name,a,b in zip(('w1_new','w2_new','prediction','loss'),gold,got)}
        comparisons.update({f'vjp_{name}':compare(a,b) for name,a,b in zip(NAMES,gold_grad,got_grad)})
        fp64,fd_target,fd_valid = make_case('cpu',torch.float64,valid_mode=args.valid,**shape)
        fd_probes = probes_for(call_reference(fp64,fd_target,fd_valid))
        fd = directional_fd(fp64,fd_target,fd_valid,fd_probes)
        gpu = torch.cuda.get_device_name() if args.device == 'cuda' else None
        try: tilelang_version = importlib.metadata.version('tilelang')
        except importlib.metadata.PackageNotFoundError: tilelang_version = None
        capability = list(torch.cuda.get_device_capability()) if gpu else None
        result.update(status='pass' if all(c['passed'] for c in comparisons.values()) and all(c['passed'] for c in fd.values()) else 'fail',
                      gpu=gpu, torch=torch.__version__, torch_cuda=torch.version.cuda, python=platform.python_version(),
                      tilelang=tilelang_version, capability=capability,
                      is_a100_name_and_sm80=bool(gpu and 'A100' in gpu.upper() and capability == [8,0]),
                      same_rounding_oracle='tiled torch.bmm eager' if args.backend!='reference' else 'FP64 torch analytic',
                      comparisons=comparisons, fp64_finite_difference=fd,
                      limitations=['FP64 finite difference is reference-only', 'short synthetic already-selected routes; not a VLA',
                                   'mixed precision analytic gradients approximate full-precision update; cast semantics differ from old layer'])
        if args.repeat < 1 or args.warmup < 0: raise ValueError('repeat must be positive and warmup nonnegative')
        if args.device == 'cuda' and result['status']=='pass':
            # Separate no-profiler host measurements; this is an isolated update/VJP.
            def work(): calc(candidate, vals,target,valid,probes)
            for _ in range(args.warmup): work()
            torch.cuda.synchronize()
            times=[]
            for _ in range(args.repeat):
                torch.cuda.synchronize(); start=time.perf_counter(); work(); torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
            times.sort()
            result['isolated_host_ms']={'p50':times[len(times)//2], 'p95':times[min(len(times)-1,int(.95*len(times)))],
                                        'warmup':args.warmup,'repeat':args.repeat,'includes':'update + outer VJP; synchronization'}
    except Exception as e:
        result.update(status='error',error_type=type(e).__name__,error=str(e))
    text=json.dumps(result,indent=2,allow_nan=False)
    if args.output:
        output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True); output.write_text(text+'\n')
    print(text)
    return 0 if result['status']=='pass' else 2


if __name__ == '__main__':
    raise SystemExit(main())
