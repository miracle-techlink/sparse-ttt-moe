#!/usr/bin/env python3
"""Generate an isolated, NVTX-instrumented copy of the reference benchmark.

The generated program performs a single captured feedback event after warmup;
it intentionally omits sampling and cannot be used for E2E latency. The
original benchmark and its timings remain unchanged. Pass --skip-meta,
--skip-baseline, --kind ttt, --warmup >= 1 and --repeat 1 to the output.
"""
import argparse
from pathlib import Path


def replace_once(source, before, after):
    n=source.count(before)
    if n!=1:
        raise RuntimeError(f'expected one instrumentation anchor, found {n}: {before!r}')
    return source.replace(before,after,1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path(__file__).with_name('benchmark_lingbot_e2e_reference.py'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    src=args.source.read_text()
    src=replace_once(src,'    use_eager_fused_reference(moe)\n',
        '    use_eager_fused_reference(moe)\n'
        '    from lingbot_e2e_trace_ranges import install as install_trace_ranges\n'
        '    install_trace_ranges(moe)\n')
    src=replace_once(src,
        '        vel=velocity(bound,action,torch.zeros(1,device=\'cuda\',dtype=action.dtype))\n'
        '        loss=physical_loss(head,vel,action,target,target_mask)\n'
        '        updated=inner_update(loss,bound,eta_tensor,create_graph=create_graph)\n',
        '        with torch.cuda.nvtx.range(\'feedback_velocity_forward\'):\n'
        '            vel=velocity(bound,action,torch.zeros(1,device=\'cuda\',dtype=action.dtype))\n'
        '        with torch.cuda.nvtx.range(\'feedback_loss\'):\n'
        '            loss=physical_loss(head,vel,action,target,target_mask)\n'
        '        with torch.cuda.nvtx.range(\'feedback_inner_backward_and_update\'):\n'
        '            updated=inner_update(loss,bound,eta_tensor,create_graph=create_graph)\n')
    start='            for i in range(a.warmup):\n                nxt=event(); sample(nxt)\n'
    end="            result['memory']['timed_rollout_peak_allocated_bytes']=torch.cuda.max_memory_allocated()\n"
    if src.count(start)!=1 or src.count(end)!=1:
        raise RuntimeError('timing-stage anchors changed; inspect benchmark before tracing')
    before,rest=src.split(start,1)
    _,after=rest.split(end,1)
    block=(
        '            if a.kind != \'ttt\' or not a.skip_meta or not a.skip_baseline:\n'
        '                raise RuntimeError(\'trace requires --kind ttt --skip-meta --skip-baseline\')\n'
        '            for _ in range(a.warmup):\n'
        '                nxt=event()\n'
        '            torch.cuda.synchronize()\n'
        '            torch.cuda.cudart().cudaProfilerStart()\n'
        '            with torch.cuda.nvtx.range(\'captured_feedback_event\'):\n'
        '                nxt=event()\n'
        '            torch.cuda.synchronize()\n'
        '            torch.cuda.cudart().cudaProfilerStop()\n'
        '            result[\'timing\'][\'note\']=\'instrumented single event; do not use as latency\'\n'
        +end)
    src=before+block+after
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(src)
    print(f'wrote isolated traced copy: {args.output}')


if __name__=='__main__': main()
