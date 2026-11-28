"""Small semantic regression tests; not a training-quality benchmark."""
import unittest

import torch

from sparse_ttt import FastState, SparseTTTReference


class SparseTTTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.model = SparseTTTReference(width=3, hidden=4, experts=3, topk=1, sensor_dim=2).double()
        self.state = self.model.initial_state(2)
        self.context = torch.randn(2, 3, dtype=torch.float64)
        self.action = torch.randn(2, 3, dtype=torch.float64)
        self.target = torch.randn(2, 2, dtype=torch.float64)
        self.valid = torch.ones(2, dtype=torch.bool)

    def test_flow_is_read_only_and_top1_router_has_gradient(self):
        before = self.state.w1.clone()
        noise = torch.randn(2, 3, dtype=torch.float64)
        out = self.model.action_flow(self.context, noise, self.state, steps=4)
        self.assertTrue(torch.equal(before, self.state.w1))
        self.assertTrue(torch.equal(self.state.version, torch.zeros(2, dtype=torch.long)))
        router_grad, = torch.autograd.grad(out.square().sum(), (self.model.router.weight,))
        self.assertGreater(router_grad.abs().sum().item(), 0.0)

    def test_zero_fast_state_leaves_slow_base_action_field(self):
        zero = FastState(torch.zeros_like(self.state.w1), torch.zeros_like(self.state.w2), self.state.version)
        tau = torch.full((2, 1), 0.25, dtype=torch.float64)
        field = self.model.action_field(self.context, self.action, tau, zero)
        expected = self.model.base_action(torch.cat((self.context, self.action, tau), dim=-1))
        self.assertTrue(torch.allclose(field, expected))

    def test_inactive_nan_action_inputs_do_not_pollute_outputs_or_gradients(self):
        active = torch.tensor([True, False])
        noise = torch.randn(2, 3, dtype=torch.float64)
        clean = self.model.action_flow(self.context, noise, self.state, steps=2, active=active)
        clean_grads = torch.autograd.grad(clean.sum(),
            (self.model.router.weight, self.model.base_action.weight, self.model.w0_1), retain_graph=True)
        context_nan, noise_nan = self.context.clone(), noise.clone()
        context_nan[1], noise_nan[1] = float('nan'), float('nan')
        mask = active[:, None, None, None]
        bad_state = FastState(torch.where(mask, self.state.w1, torch.full_like(self.state.w1, float('nan'))),
                              torch.where(mask, self.state.w2, torch.full_like(self.state.w2, float('nan'))),
                              self.state.version)
        out = self.model.action_flow(context_nan, noise_nan, bad_state, steps=2, active=active)
        grads = torch.autograd.grad(out.sum(),
            (self.model.router.weight, self.model.base_action.weight, self.model.w0_1))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out, clean))
        for got, expected in zip(grads, clean_grads):
            self.assertTrue(torch.isfinite(got).all())
            self.assertTrue(torch.allclose(got, expected))

    def test_sparse_write_and_session_independence(self):
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        out, _, _ = self.model.commit(self.state, pending, self.target)
        # Changing only session 0 feedback must not alter session 1 state.
        alternate = self.target.clone()
        alternate[0] += 5
        out_alt, _, _ = self.model.commit(self.state, pending, alternate)
        self.assertTrue(torch.equal(out.w1[1], out_alt.w1[1]))
        self.assertTrue(torch.equal(out.w2[1], out_alt.w2[1]))
        selected = torch.zeros(2, 3, dtype=torch.bool).scatter(1, pending.indices, True)
        self.assertTrue(torch.equal(out.w1[~selected], self.state.w1[~selected]))
        self.assertTrue(torch.equal(out.w2[~selected], self.state.w2[~selected]))
        self.assertTrue(torch.equal(out.version, torch.ones(2, dtype=torch.long)))
        self.assertFalse(out.w1.requires_grad)  # online mode has no outer graph

    def test_invalid_feedback_does_not_change_state_even_with_nan(self):
        valid = torch.tensor([True, False])
        target = self.target.clone()
        target[1] = float('nan')
        # Future feedback availability is decided at commit, not exposed at begin.
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        out, pred, loss = self.model.commit(self.state, pending, target, feedback_valid=valid)
        self.assertTrue(torch.isfinite(pred).all())
        self.assertEqual(loss[1].item(), 0.0)
        self.assertTrue(torch.equal(out.w1[1], self.state.w1[1]))
        self.assertTrue(torch.equal(out.w2[1], self.state.w2[1]))
        self.assertTrue(torch.equal(out.version, torch.tensor([1, 0])))

    def test_stale_transition_and_reset_generation_are_rejected(self):
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        out, _, _ = self.model.commit(self.state, pending, self.target)
        with self.assertRaisesRegex(ValueError, 'stale transition'):
            self.model.commit(out, pending, self.target)
        # Reset at version zero must not create another version zero (ABA).
        reset = self.model.reset(self.state, torch.tensor([True, False]))
        self.assertTrue(torch.equal(reset.version, torch.tensor([1, 0])))
        with self.assertRaisesRegex(ValueError, 'stale transition'):
            self.model.commit(reset, pending, self.target)
        self.assertTrue(torch.equal(reset.w1[0], self.model.w0_1))
        self.assertTrue(torch.equal(reset.w1[1], self.state.w1[1]))

    def test_reset_in_nonconsumed_lane_does_not_block_valid_lane(self):
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        reset = self.model.reset(self.state, torch.tensor([False, True]))
        result, _, _ = self.model.commit(reset, pending, self.target,
                                         feedback_valid=torch.tensor([True, False]))
        self.assertTrue(torch.equal(result.version, torch.tensor([1, 1])))
        self.assertTrue(torch.equal(result.w1[1], reset.w1[1]))
        with self.assertRaisesRegex(ValueError, 'stale transition'):
            self.model.commit(result, pending, self.target,
                              feedback_valid=torch.tensor([True, False]))

    def test_no_feedback_is_a_true_noop(self):
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        target = torch.full_like(self.target, float('nan'))
        state, prediction, loss = self.model.commit(
            self.state, pending, target, feedback_valid=torch.zeros(2, dtype=torch.bool))
        self.assertIs(state, self.state)
        self.assertIsNone(prediction)
        self.assertTrue(torch.equal(loss, torch.zeros(2, dtype=torch.float64)))
        self.assertTrue(torch.equal(state.version, self.state.version))

        # No graph is needed for a no-op, even when meta mode is requested.
        with torch.no_grad():
            untracked = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        same_state, prediction, loss = self.model.commit(
            self.state, untracked, target, feedback_valid=torch.zeros(2, dtype=torch.bool), exact_meta=True)
        self.assertIs(same_state, self.state)
        self.assertIsNone(prediction)
        self.assertTrue(torch.equal(loss, torch.zeros(2, dtype=torch.float64)))

    def test_replayed_successful_lane_rejected_and_other_lane_can_arrive_later(self):
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        first_lane = torch.tensor([True, False])
        second_lane = torch.tensor([False, True])
        state1, _, _ = self.model.commit(self.state, pending, self.target, feedback_valid=first_lane)
        with self.assertRaisesRegex(ValueError, 'stale transition'):
            self.model.commit(state1, pending, self.target, feedback_valid=first_lane)
        state2, _, _ = self.model.commit(state1, pending, self.target, feedback_valid=second_lane)
        self.assertTrue(torch.equal(state2.version, torch.tensor([1, 1])))
        self.assertTrue(torch.equal(state2.w1[0], state1.w1[0]))

    def test_inactive_nan_inputs_and_targets_are_masked(self):
        context, action, target = self.context.clone(), self.action.clone(), self.target.clone()
        context[1] = float('nan')
        action[1] = float('nan')
        target[1] = float('nan')
        pending = self.model.begin_transition(context, action, self.state, torch.tensor([True, False]))
        result, prediction, loss = self.model.commit(self.state, pending, target)
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertTrue(torch.isfinite(loss).all())
        self.assertTrue(torch.equal(result.w1[1], self.state.w1[1]))
        with self.assertRaisesRegex(ValueError, 'active context'):
            self.model.begin_transition(context, action, self.state, self.valid)

    def test_online_inside_outer_no_grad_and_meta_gate_guard(self):
        with torch.no_grad():
            state = self.model.initial_state(2)
            action = self.model.action_flow(self.context, self.action, state)
            pending = self.model.begin_transition(self.context, action, state, self.valid)
            out, _, _ = self.model.commit(state, pending, self.target)
        self.assertTrue(torch.isfinite(out.w1).all())
        self.assertFalse(out.w1.requires_grad)
        # A tracked W0 plus an untracked routing gate is not exact meta training.
        tracked_state = self.model.initial_state(2)
        with torch.no_grad():
            untracked_pending = self.model.begin_transition(self.context, self.action, tracked_state, self.valid)
        with self.assertRaisesRegex(ValueError, 'gradient tracking'):
            self.model.commit(tracked_state, untracked_pending, self.target, exact_meta=True)

    def test_commit_rejects_inference_mode(self):
        pending = self.model.begin_transition(self.context, self.action, self.state, self.valid)
        with torch.inference_mode():
            with self.assertRaisesRegex(ValueError, 'not inference_mode'):
                self.model.commit(self.state, pending, self.target)

    def test_exact_meta_requires_tracked_begin_even_with_frozen_router(self):
        # A frozen router can still transmit gradients from a trainable encoder.
        self.model.router.weight.requires_grad_(False)
        self.model.router.bias.requires_grad_(False)
        learned_context = self.context.clone().requires_grad_(True)
        with torch.no_grad():
            untracked = self.model.begin_transition(learned_context, self.action, self.state, self.valid)
        with self.assertRaisesRegex(ValueError, 'gradient tracking'):
            self.model.commit(self.state, untracked, self.target, exact_meta=True)
        tracked = self.model.begin_transition(learned_context, self.action, self.state, self.valid)
        updated, _, _ = self.model.commit(self.state, tracked, self.target, exact_meta=True)
        encoder_grad, = torch.autograd.grad(updated.w1.square().sum() + updated.w2.square().sum(),
                                           (learned_context,))
        self.assertTrue(torch.isfinite(encoder_grad).all())
        self.assertGreater(encoder_grad.abs().sum().item(), 0.0)

    def test_exact_meta_gradient_matches_finite_difference(self):
        torch.manual_seed(41)
        direction = torch.randn_like(self.model.w0_1)
        direction /= direction.norm()
        noise = torch.randn(2, 3, dtype=torch.float64)

        def objective():
            state = self.model.initial_state(2)
            pending = self.model.begin_transition(self.context, self.action, state, self.valid)
            updated, _, _ = self.model.commit(state, pending, self.target, exact_meta=True)
            return self.model.action_flow(self.context, noise, updated, steps=2).square().sum()

        loss = objective()
        grad, = torch.autograd.grad(loss, (self.model.w0_1,))
        directional = (grad * direction).sum().item()
        eps = 1e-5
        with torch.no_grad():
            original = self.model.w0_1.clone()
            self.model.w0_1.copy_(original + eps * direction)
        plus = objective().item()
        with torch.no_grad():
            self.model.w0_1.copy_(original - eps * direction)
        minus = objective().item()
        with torch.no_grad():
            self.model.w0_1.copy_(original)
        finite_diff = (plus - minus) / (2 * eps)
        self.assertAlmostEqual(directional, finite_diff, delta=1e-7)

    def test_two_consecutive_events_exact_meta_matches_finite_difference(self):
        torch.manual_seed(73)
        direction = torch.randn_like(self.model.w0_1)
        direction /= direction.norm()
        context2 = torch.randn(2, 3, dtype=torch.float64)
        action2 = torch.randn(2, 3, dtype=torch.float64)
        target2 = torch.randn(2, 2, dtype=torch.float64)
        noise = torch.randn(2, 3, dtype=torch.float64)

        def objective():
            state = self.model.initial_state(2)
            for context, action, target in ((self.context, self.action, self.target),
                                            (context2, action2, target2)):
                pending = self.model.begin_transition(context, action, state, self.valid)
                state, _, _ = self.model.commit(state, pending, target, exact_meta=True)
            if not torch.equal(state.version, torch.tensor([2, 2])):
                raise AssertionError('two valid transitions did not commit')
            return self.model.action_flow(context2, noise, state, steps=2).square().sum()

        loss = objective()
        grad, = torch.autograd.grad(loss, (self.model.w0_1,))
        directional = (grad * direction).sum().item()
        eps = 1e-5
        with torch.no_grad():
            original = self.model.w0_1.clone()
            self.model.w0_1.copy_(original + eps * direction)
        plus = objective().item()
        with torch.no_grad():
            self.model.w0_1.copy_(original - eps * direction)
        minus = objective().item()
        with torch.no_grad():
            self.model.w0_1.copy_(original)
        self.assertAlmostEqual(directional, (plus - minus) / (2 * eps), delta=1e-7)


class AnalyticUpdateTests(unittest.TestCase):
    def setUp(self):
        from sparse_ttt.ops.sparse_ttt.naive import physical_inner_grads
        self.fn = physical_inner_grads
        torch.manual_seed(77)
        self.inputs = [torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in
                       ((2,3),(2,2,3,4),(2,2,4,3),(2,2),(2,3),(2,))]
        self.target=torch.randn(2,2,dtype=torch.float64)
        self.valid=torch.tensor([True,True])

    def test_analytic_inner_grads_and_meta_vjp(self):
        q,w1,w2,g,C,b=self.inputs
        pred,loss,d1,d2=self.fn(q,w1,w2,g,C,b,self.target,self.valid)
        hidden=torch.tanh(torch.einsum('bd,bkdh->bkh',q,w1))
        values=torch.einsum('bkh,bkhd->bkd',hidden,w2)
        raw=(values*g.unsqueeze(-1)).sum(1)@C.T+b
        rawloss=0.5*(raw-self.target).square().mean(-1)
        r1,r2=torch.autograd.grad(rawloss.sum(),(w1,w2),create_graph=True)
        torch.testing.assert_close(pred,raw,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(loss,rawloss,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(d1,r1,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(d2,r2,rtol=1e-12,atol=1e-12)
        probe1,probe2=torch.randn_like(d1),torch.randn_like(d2)
        got=torch.autograd.grad((d1*probe1).sum()+(d2*probe2).sum(),self.inputs,retain_graph=True)
        want=torch.autograd.grad((r1*probe1).sum()+(r2*probe2).sum(),self.inputs)
        for left,right in zip(got,want):
            torch.testing.assert_close(left,right,rtol=1e-11,atol=1e-11)

    def test_invalid_nan_lane_and_zero_grad(self):
        q,w1,w2,g,C,b=self.inputs
        q=q.detach().clone(); w1=w1.detach().clone(); w2=w2.detach().clone()
        g=g.detach().clone(); target=self.target.clone()
        q[1]=float('nan'); w1[1]=float('nan'); w2[1]=float('nan'); g[1]=float('nan'); target[1]=float('nan')
        pred,loss,d1,d2=self.fn(q,w1,w2,g,C,b,target,torch.tensor([True,False]))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertEqual(loss[1].item(),0)
        self.assertTrue(torch.equal(d1[1],torch.zeros_like(d1[1])))
        self.assertTrue(torch.equal(d2[1],torch.zeros_like(d2[1])))

    def test_chunk_is_sum_at_frozen_state_not_sequential(self):
        from sparse_ttt.ops.sparse_ttt.naive import physical_update,physical_update_frozen_chunk
        q,w1,w2,g,C,b=self.inputs
        qseq=torch.stack((q,q*0.5),dim=1)
        gseq=torch.stack((g,g),dim=1)
        target=torch.stack((self.target,self.target+0.3),dim=1)
        valid=torch.ones((2,2),dtype=torch.bool)
        cw1,cw2,_,_=physical_update_frozen_chunk(qseq,w1,w2,gseq,C,b,target,valid,0.1)
        _,_,a1,a2=self.fn(q,w1,w2,g,C,b,target[:,0],valid[:,0])
        _,_,b1,b2=self.fn(qseq[:,1],w1,w2,g,C,b,target[:,1],valid[:,1])
        torch.testing.assert_close(cw1,w1-0.1*(a1+b1))
        torch.testing.assert_close(cw2,w2-0.1*(a2+b2))
        sw1,sw2,_,_=physical_update(q,w1,w2,g,C,b,target[:,0],valid[:,0],0.1)
        sw1,sw2,_,_=physical_update(qseq[:,1],sw1,sw2,g,C,b,target[:,1],valid[:,1],0.1)
        self.assertGreater((sw1-cw1).abs().max().item(),1e-10)

    def test_emulated_two_event_meta_matches_analytic(self):
        from sparse_ttt import SparseTTTLayer
        torch.manual_seed(30)
        eager=SparseTTTLayer(width=3,hidden=4,experts=3,topk=2,sensor_dim=2,backend='eager').double()
        emulated=SparseTTTLayer(width=3,hidden=4,experts=3,topk=2,sensor_dim=2,backend='emulated').double()
        emulated.load_state_dict(eager.state_dict())
        context=torch.randn(2,3,dtype=torch.float64)
        act=torch.randn(2,3,dtype=torch.float64)
        targets=torch.randn(2,2,2,dtype=torch.float64)
        def run(model):
            state=model.initial_state(2)
            for t in range(2):
                pending=model.begin_transition(context,act,state,torch.ones(2,dtype=torch.bool))
                state,_,_=model.commit(state,pending,targets[t],exact_meta=True)
            final=model.action_flow(context,act,state,steps=2)
            loss=final.square().sum()
            grads=torch.autograd.grad(loss,(model.w0_1,model.w0_2,model.physical_head.weight,model.router.weight))
            return final,grads
        out_a,grad_a=run(eager); out_b,grad_b=run(emulated)
        torch.testing.assert_close(out_a,out_b,rtol=1e-10,atol=1e-10)
        for a,b in zip(grad_a,grad_b): torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
