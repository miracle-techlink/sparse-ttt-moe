#!/usr/bin/env python3
"""CPU FP64 synthetic end-to-end inner physical loss + flow outer meta test.

Standalone mathematical check, *not* LingBot or a robot experiment. Two
nonlinear token-routed fast-expert layers feed an action-conditioned physical
sensor predictor and a separate flow velocity predictor. Routes are fixed to
stay within a differentiable top-k region; gates and token activations remain
fully differentiable. Sensor outcomes are synthetic observed feedback and
future expert actions are synthetic labels, never inferred from sensors.
"""
import argparse
import json
import platform
from pathlib import Path
import sys
import torch


torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
D, H, E, L, T, P = 3, 4, 3, 2, 2, 2
ROUTES = torch.tensor([[[0, 1], [1, 2]], [[0, 1], [1, 2]]], dtype=torch.long)


def unpack(theta):
    offset = 0
    def take(*shape):
        nonlocal offset
        n = 1
        for v in shape: n *= v
        result = theta[offset:offset+n].reshape(shape)
        offset += n
        return result
    c = take(2*D, D)
    a = take(2*D+1, D)
    router = take(L, D, E)
    phead = take(D, P)
    ahead = take(D, D)
    assert offset == theta.numel()
    return c, a, router, phead, ahead


def fast_layers(z, w1, w2, router):
    """Fixed indices; gate/value dependence on z, theta and both layers remains."""
    for layer in range(L):
        logits = z @ router[layer]
        ids = ROUTES[layer]
        weights = torch.softmax(logits.gather(1, ids), dim=-1)
        chosen1, chosen2 = w1[layer][ids], w2[layer][ids]
        hidden = torch.tanh(torch.einsum('td,tkdh->tkh', z, chosen1))
        expert = torch.einsum('tkh,tkhd->tkd', hidden, chosen2)
        z = torch.tanh(z + 0.3*(weights[...,None]*expert).sum(dim=1))
    return z


def physical(theta, w, context, executed_action):
    c, _, router, phead, _ = unpack(theta)
    z = torch.tanh(torch.cat((context, executed_action), dim=-1) @ c)
    return fast_layers(z, *w, router) @ phead


def velocity(theta, w, context, noised_action, tau):
    _, a, router, _, ahead = unpack(theta)
    z = torch.tanh(torch.cat((context, noised_action, tau), dim=-1) @ a)
    return fast_layers(z, *w, router) @ ahead


def physical_loss(theta, w, data):
    pred = physical(theta, w, data['past_context'], data['executed_action'])
    return 0.5*(pred - data['sensor_outcome'].detach()).square().mean()


def flow_loss(theta, w, data):
    # Independent future expert label, not the logged executed policy action.
    tau, noise, expert = data['tau'].detach(), data['noise'].detach(), data['future_expert_action'].detach()
    # Match the inspected LingBot convention: tau=0 is the clean action.
    x = (1-tau)*expert + tau*noise
    pred = velocity(theta, w, data['future_context'], x, tau)
    return 0.5*(pred - (noise-expert)).square().mean()


def unroll(theta, w0, eta, events, create_graph):
    w = w0
    losses = []
    for datum in events:
        li = physical_loss(theta, w, datum)
        g = torch.autograd.grad(li, w, create_graph=create_graph)
        w = tuple(ww - eta*gg for ww,gg in zip(w,g))
        losses.append(li)
    return w, losses


def norm(x):
    return torch.linalg.vector_norm(x).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(641021)
    ntheta = (2*D)*D + (2*D+1)*D + L*D*E + D*P + D*D
    theta = (0.35*torch.randn(ntheta)).requires_grad_()
    w = ((0.35*torch.randn(L,E,D,H)).requires_grad_(),
         (0.35*torch.randn(L,E,H,D)).requires_grad_())
    eta = torch.tensor(0.13, requires_grad=True)
    def event():
        return dict(past_context=torch.randn(T,D), executed_action=torch.randn(T,D),
                    sensor_outcome=torch.randn(T,P))
    events = [event(),event()]
    future = dict(future_context=torch.randn(T,D), future_expert_action=torch.randn(T,D),
                  noise=torch.randn(T,D), tau=torch.tensor([[0.27],[0.71]]))

    # First event: explicitly assemble the update's vector-Jacobian products.
    inner = physical_loss(theta,w,events[0])
    g = torch.autograd.grad(inner,w,create_graph=True)
    wn = tuple(ww-eta*gg for ww,gg in zip(w,g))
    outer = flow_loss(theta,wn,future)
    exact = torch.autograd.grad(outer,(*w,theta,eta),retain_graph=True)
    u = torch.autograd.grad(outer,wn,retain_graph=True)
    # Hold u constant to compute Hessian-vector and mixed-derivative products.
    h_w = torch.autograd.grad(g,w,grad_outputs=tuple(x.detach() for x in u),retain_graph=True)
    h_theta = torch.autograd.grad(g,theta,grad_outputs=tuple(x.detach() for x in u),retain_graph=True)[0]
    separate = tuple(x.detach().requires_grad_() for x in wn)
    direct_theta = torch.autograd.grad(flow_loss(theta,separate,future),theta)[0]
    assembled = tuple(uu-eta*hh for uu,hh in zip(u,h_w)) + (
        direct_theta-eta*h_theta,
        -sum((uu*gg).sum() for uu,gg in zip(u,g)),
    )
    assembly_errors = [torch.max(torch.abs(x-y)).item() for x,y in zip(exact,assembled)]
    # A genuine shared loss has off-diagonal blocks between selected experts.
    cross = torch.autograd.grad(g[0][0,0].sum(),w[0],retain_graph=True)[0][0,1]
    cross_hessian_norm = norm(cross)

    # Two completed interaction events, then independent future flow loss.
    w2, inner_values = unroll(theta,w,eta,events,create_graph=True)
    outer2 = flow_loss(theta,w2,future)
    grad2 = torch.autograd.grad(outer2,(*w,theta,eta),retain_graph=True)
    # First-order surrogate suppresses Hessian and mixed paths, preserves direct
    # initial-state and eta dependence. Pure detach severs W0 completely.
    current = w
    for data in events:
        step_loss = physical_loss(theta,current,data)
        gi = torch.autograd.grad(step_loss,current)
        current = tuple(ww-eta*gg.detach() for ww,gg in zip(current,gi))
    first_order = torch.autograd.grad(flow_loss(theta,current,future),(*w,theta,eta),retain_graph=True)
    first_order_diff = [norm(x-y) for x,y in zip(grad2,first_order)]
    detached = tuple(x.detach().requires_grad_() for x in w2)
    detached_loss = flow_loss(theta,detached,future)
    detach_w0_grads = torch.autograd.grad(detached_loss,w,allow_unused=True,retain_graph=True)
    sensor_leaf = events[0]['sensor_outcome'].detach().clone().requires_grad_()
    label_leaf = future['future_expert_action'].detach().clone().requires_grad_()
    sensor_data = dict(events[0],sensor_outcome=sensor_leaf)
    label_data = dict(future,future_expert_action=label_leaf)
    sensor_grad = torch.autograd.grad(physical_loss(theta,w,sensor_data),sensor_leaf,allow_unused=True)[0]
    label_grad = torch.autograd.grad(flow_loss(theta,w,label_data),label_leaf,allow_unused=True)[0]

    # Centered finite differences of the same two-event scalar outer objective.
    values = (*w,theta,eta)
    directions = []
    for value in values:
        direction = torch.randn_like(value)
        directions.append(direction/direction.norm().clamp_min(1e-12))
    def scalar_at(values):
        wv = tuple(x.detach().requires_grad_() for x in values[:2])
        tv = values[2].detach().requires_grad_()
        ev = values[3].detach()
        end, _ = unroll(tv,wv,ev,events,create_graph=False)
        return flow_loss(tv,end,future).item()
    eps = 1e-5
    labels = ['W0_1','W0_2','theta','eta']
    fd = {}
    for idx,label in enumerate(labels):
        plus = [x.detach().clone() for x in values]
        minus = [x.detach().clone() for x in values]
        plus[idx] += eps*directions[idx]
        minus[idx] -= eps*directions[idx]
        finite = (scalar_at(plus)-scalar_at(minus))/(2*eps)
        analytic = (grad2[idx]*directions[idx]).sum().item()
        error = abs(finite-analytic)
        fd[label] = dict(analytic=analytic, finite_difference=finite, absolute_error=error,
                         passed=error <= 2e-8+2e-5*abs(finite))

    checks = {
        'one_event_explicit_hessian_and_mixed_gradient': max(assembly_errors)<1e-10,
        'two_event_directional_finite_differences': all(x['passed'] for x in fd.values()),
        'shared_residual_cross_expert_hessian_nonzero': cross_hessian_norm>1e-8,
        'first_order_differs_from_exact': max(first_order_diff)>1e-8,
        'detach_severs_initial_state_gradient': all(x is None for x in detach_w0_grads),
        'feedback_and_expert_labels_are_stop_gradient': sensor_grad is None and label_grad is None,
        'all_values_finite': all(torch.isfinite(x).all().item() for x in (inner,outer,outer2,*grad2)),
    }
    result = dict(status='pass' if all(checks.values()) else 'fail', checks=checks,
        settings=dict(device='cpu',dtype='float64',layers=L,experts=E,topk=2,tokens=T,
                      width=D,hidden=H,inner_events=len(events),seed=641021,
                      route='fixed synthetic indices; differentiable selected gates', epsilon=eps,
                      python=sys.version.split()[0],torch=torch.__version__,platform=platform.platform(),
                      cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES')),
        loss=dict(inner0=inner.item(),inner_events=[x.item() for x in inner_values],outer_two_events=outer2.item()),
        assembly_max_abs_errors=dict(zip(labels,assembly_errors)), finite_differences=fd,
        cross_expert_hessian_block_norm=cross_hessian_norm,
        first_order_gradient_difference_l2=dict(zip(labels,first_order_diff)),
        limitations=['synthetic data, actions, future expert labels and sensor outcomes',
                     'two-layer toy model, not LingBot/VLA inference, robot or training',
                     'fixed route indices; no hard top-k boundary gradient is claimed',
                     'FP64 PyTorch reference only; no TileLang/meta-kernel comparison or timing',
                     'one-event HVP assembly and two-event directional checks; not a proof for arbitrary configurations'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if result['status']!='pass': raise SystemExit(1)


if __name__=='__main__': main()
