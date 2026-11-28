"""Differentiable action-endpoint reference tests; no robot-quality claim."""
import unittest
import os

import torch
from torch import nn

from sparse_ttt.integrations.lingbot_e2e_reference import (
    DifferentiableTTT, DifferentiableGDN, PhysicalOutcomeHead, physical_loss,
    inner_update, token_routed_read, flow_matching_inputs, action_flow_matching_loss,
)


class Qwen2TokenMoeBlock(nn.Module):
    def __init__(self, width=4, experts=3):
        super().__init__()
        self.gate = nn.Linear(width, experts, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.num_experts, self.top_k = experts, 2

    def forward(self, x):
        b, t, d = x.shape
        logits = self.gate(x).reshape(b*t, self.num_experts)
        scores = logits.softmax(-1)
        selected = scores.topk(self.top_k, dim=-1).indices
        gates = scores.gather(1, selected)
        gates = gates/gates.sum(-1, keepdim=True)
        y = torch.tanh(self.value(x))
        if getattr(self, '_ttt_export_route', False):
            return y, logits, selected, gates
        return y, logits


class SmallActionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Qwen2TokenMoeBlock() for _ in range(2))
        self.action_head = nn.Linear(4, 3)

    def forward(self, x):
        for block in self.blocks:
            x, _ = block(x)
        return self.action_head(x)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(881)
        self.device = torch.device(os.environ.get('TTT_REFERENCE_TEST_DEVICE', 'cpu'))
        self.model = SmallActionModel().to(self.device)
        self.x = torch.randn(2, 3, 4, device=self.device)
        self.executed = torch.randn(2, 3, 3, device=self.device)
        self.feedback = torch.randn(2, 3, 2, device=self.device)
        self.head = PhysicalOutcomeHead(3, 2, hidden_dim=5, device=self.device)

    def test_endpoint_inner_and_outer_meta_for_ttt_and_linear_ablation(self):
        for cls in (DifferentiableTTT, DifferentiableGDN):
            side = cls(self.model, layers=(0,1), batch=2, d=2, h=4)
            try:
                state = side.initial_state()
                with side.use_state(state):
                    v = self.model(self.x)
                loss = physical_loss(self.head, v, self.executed, self.feedback)
                eta = torch.tensor(.07, device=self.device, requires_grad=True)
                next_state = inner_update(loss, state, eta, create_graph=True)
                with side.use_state(next_state):
                    future = self.model(self.x*.73)
                outer = future.square().mean()
                first = state[0][0]
                grads = torch.autograd.grad(outer, (first, eta, side.down['0'], self.head.net[0].weight))
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertTrue(all(float(g.abs().sum()) > 0 for g in grads))
                self.assertEqual(sum(t.numel() for t in state[0]), 2*3*2*2*4)
            finally:
                side.close()
            self.assertFalse(any(getattr(b, '_ttt_export_route', False) for b in self.model.blocks))

    def test_endpoints_mask_invalid_and_do_not_differentiate_labels(self):
        velocity = torch.randn(2, 3, 3, device=self.device, requires_grad=True)
        action = self.executed.clone().requires_grad_()
        feedback = self.feedback.clone().requires_grad_()
        mask = torch.ones_like(feedback, dtype=torch.bool)
        mask[0,0,0] = False
        with torch.no_grad(): feedback[0,0,0] = float('nan')
        loss = physical_loss(self.head, velocity, action, feedback, mask)
        v_grad, action_grad, feedback_grad = torch.autograd.grad(
            loss, (velocity, action, feedback), allow_unused=True)
        self.assertTrue(torch.isfinite(v_grad).all())
        self.assertIsNone(action_grad)
        self.assertIsNone(feedback_grad)
        with self.assertRaises(ValueError):
            physical_loss(self.head, velocity, action, feedback, torch.zeros_like(mask))

    def test_routed_read_is_double_differentiable(self):
        q = torch.randn(1,2,2, device=self.device, dtype=torch.double, requires_grad=True)
        a = torch.randn(1,3,2,3, device=self.device, dtype=torch.double, requires_grad=True)
        b = torch.randn(1,3,3,2, device=self.device, dtype=torch.double, requires_grad=True)
        gates = torch.randn(1,2,2, device=self.device, dtype=torch.double, requires_grad=True)
        idx = torch.tensor([[[0,1],[1,2]]], device=self.device)
        fn = lambda q,a,b,g: token_routed_read(q,idx,g,a,b)
        self.assertTrue(torch.autograd.gradcheck(fn, (q,a,b,gates)))
        self.assertTrue(torch.autograd.gradgradcheck(fn, (q,a,b,gates)))

    def test_native_gdn_event_capture_is_one_replay_and_graph_connected(self):
        side = DifferentiableGDN(self.model, layers=(0,1), batch=2, d=2, h=4)
        try:
            state = side.initial_state()
            with side.use_state(state), side.capture_native_events() as events:
                self.model(self.x)
            self.assertEqual(set(events), {0,1})
            self.assertTrue(events[0][0].requires_grad)
            self.assertTrue(events[0][2].requires_grad)
            with self.assertRaisesRegex(RuntimeError, 'exactly once'):
                with side.use_state(state), side.capture_native_events():
                    self.model(self.x)
                    self.model(self.x)
        finally:
            side.close()

    def test_flow_inputs_use_lingbot_direction_and_never_leak_missing_target(self):
        actions = self.executed.clone().requires_grad_()
        noise = torch.randn_like(actions, requires_grad=True)
        tau = torch.tensor([.2,.7], device=self.device, requires_grad=True)
        mask = torch.ones_like(actions, dtype=torch.bool)
        mask[0,1,2] = False
        missing_nan = actions.detach().clone()
        missing_nan[0,1,2] = float('nan')
        x, u, _ = flow_matching_inputs(missing_nan, noise, tau, mask)
        self.assertEqual(x[0,1,2].item(), 0.)
        self.assertEqual(u[0,1,2].item(), 0.)
        torch.testing.assert_close(x[1], .3*actions.detach()[1]+.7*noise.detach()[1])
        torch.testing.assert_close(u[1], noise.detach()[1]-actions.detach()[1])
        self.assertFalse(x.requires_grad)
        self.assertFalse(u.requires_grad)
        altered = missing_nan.clone(); altered[0,1,2] = 123456.
        x2, u2, _ = flow_matching_inputs(altered, noise, tau, mask)
        torch.testing.assert_close(x,x2)
        torch.testing.assert_close(u,u2)

    def test_two_event_flow_endpoint_meta_and_labels_detached(self):
        self.model.double()
        side = DifferentiableTTT(self.model, layers=(0,1), batch=2, d=2, h=4, scale=.8).double()
        try:
            # The normal small random initialization makes eta's signal very
            # close to finite-difference precision in this tiny synthetic net.
            # Strengthen the sidecar for a meaningful two-event derivative test.
            with torch.no_grad():
                for p in list(side.initial1.values())+list(side.initial2.values()):
                    p.mul_(20)
            state = side.initial_state()
            initial = state
            eta = torch.tensor(.19, device=self.device, dtype=torch.double, requires_grad=True)
            actions = [torch.randn(2,3,3, device=self.device, dtype=torch.double, requires_grad=True) for _ in range(3)]
            noises = [torch.randn(2,3,3, device=self.device, dtype=torch.double, requires_grad=True) for _ in range(3)]
            tau = torch.tensor([.23,.71], device=self.device, dtype=torch.double, requires_grad=True)
            weights = torch.tensor([1.,.7], device=self.device, dtype=torch.double, requires_grad=True)
            def predictor(x, flow_time):
                time_token = flow_time[:,None,None].expand(-1,x.shape[1],1).to(x.dtype)
                return self.model(torch.cat((x,time_token), dim=-1))
            for n in range(2):
                with side.use_state(state):
                    loss = action_flow_matching_loss(predictor, actions[n], noises[n], tau, weight=weights)
                state = inner_update(loss, state, eta, create_graph=True)
            with side.use_state(state):
                outer = action_flow_matching_loss(predictor, actions[2], noises[2], tau, weight=weights)
            grads = torch.autograd.grad(outer, (initial[0][0], eta, side.down['0'],
                actions[0], actions[1], actions[2], noises[0], tau, weights), allow_unused=True)
            for grad in grads[:3]:
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()), 0.)
            self.assertGreater(abs(float(grads[1])),1e-7)
            self.assertTrue(all(grad is None for grad in grads[3:]))
            # Directional finite difference across both actual action-loss
            # updates; checkpoint weights and input noise are held fixed.
            def scalar_at(step):
                w = {layer:tuple(t.detach().requires_grad_() for t in values)
                     for layer,values in initial.items()}
                for n in range(2):
                    with side.use_state(w):
                        li=action_flow_matching_loss(predictor,actions[n],noises[n],tau,weight=weights)
                    w=inner_update(li,w,step,create_graph=False)
                with side.use_state(w):
                    return action_flow_matching_loss(predictor,actions[2],noises[2],tau,weight=weights).item()
            eps=1e-5
            finite=(scalar_at(.19+eps)-scalar_at(.19-eps))/(2*eps)
            self.assertAlmostEqual(float(grads[1]),finite,delta=2e-8)
        finally:
            side.close()

    def test_flow_loss_mse_l1_weights_and_invalid_mask(self):
        target = torch.tensor([[[1.,2.]], [[3.,4.]]], device=self.device)
        noise = torch.zeros_like(target)
        tau = torch.zeros(2, device=self.device)
        weights = torch.tensor([1.,3.], device=self.device)
        prediction = torch.zeros_like(target, requires_grad=True)
        def predict(x,t):
            return prediction
        mse = action_flow_matching_loss(predict,target,noise,tau,weight=weights)
        l1 = action_flow_matching_loss(predict,target,noise,tau,weight=weights,loss_type='L1_fm')
        self.assertAlmostEqual(mse.item(), (2.5+3*12.5)/2)
        self.assertAlmostEqual(l1.item(), (1.5+3*3.5)/2)
        # Session reliability must scale the step even with B=1; dividing by
        # sum(weights) silently cancels the weight in that important case.
        one = action_flow_matching_loss(lambda x,t: prediction[:1],target[:1],noise[:1],tau[:1])
        scaled = action_flow_matching_loss(lambda x,t: prediction[:1],target[:1],noise[:1],tau[:1],
                                           weight=torch.tensor([.2],device=self.device))
        zero = action_flow_matching_loss(lambda x,t: prediction[:1],target[:1],noise[:1],tau[:1],
                                         weight=torch.zeros(1,device=self.device))
        torch.testing.assert_close(scaled,one*.2)
        self.assertEqual(zero.item(),0.)
        torch.testing.assert_close(torch.autograd.grad(zero,prediction)[0],torch.zeros_like(prediction))
        bad = torch.zeros_like(target,dtype=torch.bool)
        with self.assertRaises(ValueError): action_flow_matching_loss(predict,target,noise,tau,mask=bad)

    def test_read_backend_validation_and_same_model_vjp_hvp(self):
        with self.assertRaisesRegex(ValueError, 'read_backend'):
            DifferentiableTTT(self.model, layers=(0,), d=2, h=4, read_backend='bad')
        with self.assertRaisesRegex(ValueError, 'only for TTT'):
            DifferentiableGDN(self.model, layers=(0,), d=2, h=4, read_backend='dense')
        model1 = SmallActionModel().to(device=self.device,dtype=torch.double)
        model2 = SmallActionModel().to(device=self.device,dtype=torch.double)
        model2.load_state_dict(model1.state_dict())
        side1 = DifferentiableTTT(model1,layers=(0,1),batch=2,d=2,h=4).double()
        side2 = DifferentiableTTT(model2,layers=(0,1),batch=2,d=2,h=4,read_backend='dense').double()
        try:
            self.assertEqual(side1.read_backend,'gather')
            side2.load_state_dict(side1.state_dict())
            states1,states2=side1.initial_state(),side2.initial_state()
            def calc(side,model,states):
                with side.use_state(states):
                    out=model(self.x.double())
                inputs=(states[0][0],states[1][1],side.down['0'],model.blocks[0].gate.weight)
                grads=torch.autograd.grad(out.square().sum(),inputs,create_graph=True)
                hvp=torch.autograd.grad(grads,inputs,grad_outputs=tuple(torch.ones_like(x) for x in grads))
                return (out,*grads,*hvp)
            for actual,expected in zip(calc(side2,model2,states2),calc(side1,model1,states1)):
                torch.testing.assert_close(actual,expected,rtol=2e-9,atol=2e-10)
        finally:
            side1.close(); side2.close()


if __name__ == '__main__':
    unittest.main()
