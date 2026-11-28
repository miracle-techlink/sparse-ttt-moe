"""Full-layer two-event semantics with analytic update composition on CPU."""
import unittest
import torch
from sparse_ttt.layers import SparseTTTLayer
from sparse_ttt.ops.sparse_ttt.naive import physical_inner_grads
from sparse_ttt.backends.tilelang.gated_loss_kernel import gated_prediction_loss


class AnalyticLayerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_event_all_parameter_meta_matches_eager_and_emulated(self):
        for compute_dtype in (None, torch.bfloat16):
            with self.subTest(compute_dtype=compute_dtype):
                torch.manual_seed(407)
                ref = SparseTTTLayer(width=4, hidden=5, experts=3, topk=2, sensor_dim=2,
                                     backend='eager_analytic', compute_dtype=compute_dtype).double()
                got = SparseTTTLayer(width=4, hidden=5, experts=3, topk=2, sensor_dim=2,
                                     backend='emulated_analytic', compute_dtype=compute_dtype).double()
                got.load_state_dict(ref.state_dict())
                context = [torch.randn(2,4,dtype=torch.float64) for _ in range(2)]
                actions = [torch.randn(2,4,dtype=torch.float64) for _ in range(2)]
                outcomes = [torch.randn(2,2,dtype=torch.float64) for _ in range(2)]
                noise = torch.randn(2,4,dtype=torch.float64)
                active = torch.ones(2,dtype=torch.bool)

                def run(model):
                    state = model.initial_state(2)
                    predictions = []
                    for t in range(2):
                        pending = model.begin_transition(context[t], actions[t], state, active)
                        state, prediction, loss = model.commit(state,pending,outcomes[t],exact_meta=True)
                        predictions.extend((prediction, loss))
                    result = model.action_flow(context[-1],noise,state,steps=2)
                    outer = result.square().sum()
                    grads = torch.autograd.grad(outer, tuple(model.parameters()), allow_unused=False)
                    return (*predictions, state.w1, state.w2, result, *grads)

                expected, actual = run(ref), run(got)
                for left, right in zip(expected, actual):
                    torch.testing.assert_close(left, right, rtol=1e-7, atol=1e-9)

    def test_analytic_tilelang_does_not_fallback_to_cpu(self):
        model = SparseTTTLayer(width=3, hidden=4, experts=2, topk=1,
                               sensor_dim=2, backend='tilelang_analytic',
                               compute_dtype=torch.bfloat16)
        state = model.initial_state(1)
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            model.action_flow(torch.ones(1,3), torch.ones(1,3), state)

    def test_invalid_nan_feedback_has_zero_head_loss_hessian(self):
        torch.manual_seed(304)
        q = torch.randn(2,3,dtype=torch.float64)
        w1 = torch.randn(2,2,3,4,dtype=torch.float64)
        w2 = torch.randn(2,2,4,3,dtype=torch.float64)
        gates = torch.randn(2,2,dtype=torch.float64)
        head = torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        bias = torch.randn(2,dtype=torch.float64,requires_grad=True)
        target = torch.full((2,2),float('nan'),dtype=torch.float64)
        valid = torch.zeros(2,dtype=torch.bool)
        _, loss, _, _ = physical_inner_grads(q,w1,w2,gates,head,bias,target,valid)
        first = torch.autograd.grad(loss.sum(),(head,bias),create_graph=True)
        second = torch.autograd.grad(sum(x.sum() for x in first),(head,bias))
        for grad in (*first,*second):
            self.assertTrue(torch.isfinite(grad).all())
            torch.testing.assert_close(grad,torch.zeros_like(grad),rtol=0,atol=0)

    def test_gated_loss_rejects_wrong_shape_before_backend_dispatch(self):
        with self.assertRaisesRegex(ValueError, 'gates'):
            gated_prediction_loss(torch.zeros(2,3,4),torch.zeros(2,4),torch.zeros(5,4),
                                  torch.zeros(5),torch.zeros(2,5),torch.ones(2,dtype=torch.bool),
                                  backend='eager')


if __name__ == '__main__':
    unittest.main()
