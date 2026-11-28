#!/usr/bin/env python3
"""Offline TileLang builder parsing / Metal lowering, never CUDA validation.

This process monkeypatches tilelang.jit locally to return PrimFunc objects,
then optionally lowers for Metal without device compilation or launch. The
monkeypatch is process-local and restored afterwards. An explicit Metal
failure is NOT evidence a CUDA path will fail or succeed. In particular a
macOS Metal wheel cannot provide CUDA codegen/lowering FFI. This tool never
connects to an A100 and must not be reported as GPU correctness or performance.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',choices=('parse','metal'),default='parse')
    parser.add_argument('--output',help='Optional JSON report path')
    args=parser.parse_args()
    try:
        import tilelang
        import tvm
    except ImportError as exc:
        parser.exit(2,f'TileLang frontend unavailable: {exc}\n')

    checks={
        'validation_kernel': [('_index_kernel',(2,2,4,'int64',0,(8,0))),('_transition_kernel',(2,3,0,(8,0))),('_finite_sessions_kernel',(2,4,4,1,3,0,(8,0)))],
        'route_kernel':[('_build_forward',(2,4,2,0,(8,0))),('_build_backward',(2,4,2,0,(8,0))),('_build_route_vjp2',(2,4,2,0,(8,0))),('_build_linear_forward',(2,4,4,0,(8,0))),('_build_linear_backward',(2,4,4,0,(8,0))),('_build_linear_vjp2',(2,4,4,0,(8,0)))],
        'expert_read_kernel':[('_build_forward',(2,2,4,0,(8,0))),('_build_backward',(2,2,4,0,(8,0))),('_build_vjp2',(2,2,4,0,(8,0)))],
        'packing_kernel':[('_build_mask',(2,16,0,(8,0))),('_build_pack',(2,3,0,(8,0))),('_build_and',(2,0,(8,0))),('_build_integer_cast',(8,'int64',0,(8,0))),('_build_integer_cast',(8,'bool',0,(8,0))),('_build_cast',(8,'float32','bfloat16',0,(8,0)))],
        'state_io_kernel':[('_kernel',('gather',2,4,2,8,0,(8,0))),('_kernel',('scatter',2,4,2,8,0,(8,0))),('_kernel',('mask',2,1,2,8,0,(8,0)))],
        'matmul_kernel':[('_build_kernel',(4,16,32,64,'bfloat16',False,False,(8,0),0))],
        'gated_loss_kernel':[('_build',(2,2,4,3,0,(8,0)))],
        'gated_second_kernel':[('_build',(2,2,4,3,0,(8,0)))],
        'backprojection_second':[('_build',(2,2,4,3,0,(8,0)))],
        'physical_backprojection_kernel':[('_build',(2,2,4,3,0,(8,0)))],
        'tanh_grad_kernel':[('_build',(8,0,(8,0)))],
        'pointwise_kernel':[('_build',(8,0,(8,0)))],
        'state_update_kernel':[('_build_update',(8,8,0,(8,0)))],
        'higher_order_kernel':[('_build',(8,0,(8,0))),('_build_state_second',(8,8,0,(8,0)))],
        'vjp_kernels':[('_elementwise',(8,'tanh',0,(8,0))),('_elementwise',(8,'product',0,(8,0))),('_state_vjp',(8,8,0,(8,0))),('_gated_vjp',(2,2,4,3,0,(8,0))),('_backprojection_vjp',(2,2,4,3,0,(8,0)))],
    }

    def fake_jit(*_args,**_kwargs):
        # JIT factories normally compile on call. The underlying T.prim_func
        # still parses and validates its DSL before being returned here.
        def decorate(factory):
            return factory
        return decorate

    results=[]
    original=tilelang.jit
    try:
        tilelang.jit=fake_jit
        for mod,cases in checks.items():
            module=importlib.import_module('sparse_ttt.backends.tilelang.'+mod)
            for fun,parameters in cases:
                entry={'builder':mod+'.'+fun,'parameters':str(parameters),'status':'pass'}
                try:
                    built=getattr(module,fun)(*parameters)
                    functions=built if isinstance(built,tuple) else (built,)
                    if any(type(f).__name__!='PrimFunc' for f in functions):
                        raise TypeError('builder did not return PrimFunc objects')
                    if args.target=='metal':
                        for f in functions:
                            with tvm.target.Target('metal'):
                                tilelang.lower(f,target='metal',enable_device_compile=False)
                except Exception as exc:
                    entry.update(status='fail',error_type=type(exc).__name__,error=str(exc))
                results.append(entry)
    finally:
        tilelang.jit=original

    failed=[r for r in results if r['status']=='fail']
    report={'status':'fail' if failed else 'pass',
            'check':'T.prim_func parse only' if args.target=='parse' else 'offline Metal lowering without device compilation',
            'limitations':['not CUDA lowering or compilation','no GPU execution, numerical validation or performance measurement',
                           'a Metal lowering failure or pass does not establish CUDA behavior',
                           'sample shapes only; no completeness claim'],
            'host':platform.platform(),'python':platform.python_version(),
            'tilelang':getattr(tilelang,'__version__','unknown'),
            'builders_checked':len(results),'failures':len(failed),'results':results}
    text=json.dumps(report,indent=2,ensure_ascii=False)
    if args.output:
        output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(text+'\n',encoding='utf-8')
    print(text)
    return 1 if failed else 0


if __name__=='__main__':
    raise SystemExit(main())
