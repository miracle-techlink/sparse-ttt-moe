#!/usr/bin/env python3
"""A100 FP32 vs CPU FP64 small-model E2E functional-update comparison.

Real token-routing hook and endpoint-loss interfaces, synthetic tiny MoE model,
fixed toy inputs, no model training and no claim about full LingBot accuracy.
"""
import argparse
import json
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'tests'))
from test_lingbot_e2e_reference import SmallActionModel
from sparse_ttt.integrations.lingbot_e2e_reference import (
    DifferentiableTTT, DifferentiableGDN, PhysicalOutcomeHead, physical_loss, inner_update,
)


def bundle(model, side, head, device, dtype, data):
    model = model.to(device=device, dtype=dtype)
    side = side.to(device=device, dtype=dtype)
    head = head.to(device=device, dtype=dtype)
    values = {k: v.to(device=device, dtype=dtype) for k, v in data.items()}
    eta = torch.tensor(.07, device=device, dtype=dtype, requires_grad=True)
    state = side.initial_state()
    initial = state
    route = []
    losses = []
    for n in range(2):
        with side.use_state(state), side.capture_native_events() as events:
            velocity = model(values[f'x{n}'])
        route.append([events[i][1].detach().cpu().tolist() for i in side.layers])
        loss = physical_loss(head, velocity, values[f'action{n}'], values[f'y{n}'])
        state = inner_update(loss, state, eta, create_graph=True)
        losses.append(loss)
    with side.use_state(state), side.capture_native_events() as events:
        output = model(values['future'])
    route.append([events[i][1].detach().cpu().tolist() for i in side.layers])
    outer = (output-values['label']).square().mean()
    inputs = (initial[0][0], eta, side.down['0'], side.up['1'],
              model.blocks[0].gate.weight, head.net[0].weight)
    grads = torch.autograd.grad(outer, inputs)
    metrics = {'inner0': losses[0], 'inner1': losses[1], 'outer': outer,
               'future_output': output, 'state0': state[0][0]}
    metrics.update({k: v for k,v in zip(('grad_w0','grad_eta','grad_down',
                                         'grad_up','grad_router','grad_head'), grads)})
    return {k: v.detach().cpu().double() for k,v in metrics.items()}, route


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; choose device using CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1118)
    data = {k: torch.randn(2,3,d) for k,d in (
        ('x0',4), ('x1',4), ('future',4), ('action0',3), ('action1',3),
        ('y0',2), ('y1',2), ('label',3))}
    report = {}
    for cls in (DifferentiableTTT, DifferentiableGDN):
        model = SmallActionModel()
        side = cls(model, layers=(0,1), batch=2, d=2, h=4)
        head = PhysicalOutcomeHead(3,2,hidden_dim=5)
        base_model = {k:v.detach().clone() for k,v in model.state_dict().items()}
        base_side = {k:v.detach().clone() for k,v in side.state_dict().items()}
        base_head = {k:v.detach().clone() for k,v in head.state_dict().items()}
        expected, r_cpu = bundle(model, side, head, 'cpu', torch.float64, data)
        side.close()
        actual_model = SmallActionModel().cuda()
        actual_model.load_state_dict(base_model)
        actual_side = cls(actual_model, layers=(0,1), batch=2, d=2, h=4).cuda()
        actual_side.load_state_dict(base_side)
        actual_head = PhysicalOutcomeHead(3,2,hidden_dim=5,device='cuda')
        actual_head.load_state_dict(base_head)
        actual, r_gpu = bundle(actual_model, actual_side, actual_head, 'cuda', torch.float32, data)
        torch.cuda.synchronize()
        actual_side.close()
        errors = {}
        for key in expected:
            delta = actual[key]-expected[key]
            abs_err = delta.abs().max().item()
            rel_l2 = delta.norm().item()/max(expected[key].norm().item(), 1e-12)
            errors[key] = {'max_abs': abs_err, 'relative_l2': rel_l2,
                           'passed': bool(abs_err <= 2e-5 and rel_l2 <= 2e-3)}
        report[cls.__name__] = {'routes_identical': r_cpu == r_gpu, 'errors': errors,
                                'pass': r_cpu == r_gpu and all(v['passed'] for v in errors.values())}
    result = {'status':'pass' if all(v['pass'] for v in report.values()) else 'fail',
              'device':torch.cuda.get_device_name(0), 'gpu_dtype':'float32', 'reference':'cpu float64',
              'scope':'two layers, synthetic MoE, two physical events, action output/meta gradient; not full LingBot',
              'comparisons':report}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if result['status']!='pass': raise SystemExit(1)


if __name__ == '__main__':
    main()
