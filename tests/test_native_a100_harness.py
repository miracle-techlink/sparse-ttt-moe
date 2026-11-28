"""Check coverage/negative behavior of the native A100 validation harness.

CPU emulation here is not GPU kernel validation. All failures are intentionally
reported by the harness rather than converted to successful fallback results.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import torch


path = Path(__file__).resolve().parents[1] / 'benchmarks' / 'verify_a100.py'
spec = importlib.util.spec_from_file_location('native_verify_a100', path)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def case():
    return SimpleNamespace(device='cpu', backend='emulated_native', dtype='float64',
        compute_dtype='none', batch=2, experts=4, topk=2, width=4, hidden=5,
        sensor_dim=2, flow_steps=2, events=2, min_route_margin=0., seed=123,
        atol=5e-3, rtol=1e-2, grad_max_rel_l2=.1, grad_min_cos=.98,
        grad_norm_floor=1e-6, fd_atol=1e-7, fd_rtol=1e-4, output=None)


class NativeHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_events_all_named_grads_route_and_semantics(self):
        args = case()
        result = verify.execute(args)
        self.assertEqual(result['status'], 'pass', result.get('failed_checks'))
        checks = result['candidate_vs_same_state_and_compute_dtype_eager']
        self.assertEqual(len([k for k in checks if k.startswith('outer_grad:')]), 13)
        self.assertTrue(result['fixed_route_match'])
        self.assertTrue(result['candidate_hvp_checked'])  # CPU emulation only
        self.assertTrue(all(result['semantic_checks'].values()))
        self.assertEqual(len(result['route_margins']['candidate']['values_per_event_session']), 3)
        for i in range(2):
            for key in ('physical_prediction', 'physical_loss', 'state1', 'state2',
                        'inner_grad1', 'inner_grad2', 'inner_hvp1', 'inner_hvp2'):
                self.assertTrue(checks[f'event{i}:{key}']['passed'], (i, key))

    def test_no_hvp_path_still_checks_first_outer_meta_gradient(self):
        args = case()
        torch.manual_seed(args.seed)
        model = verify.make_model(args, torch.device('cpu'), torch.float64, 'emulated_native', None)
        verify.force_stable_router(model)
        data = verify.make_input(args, torch.device('cpu'), torch.float64)
        state = model.initial_state(args.batch)
        routes, metrics = verify.metrics_case(model, data, args.flow_steps,
            (torch.ones_like(state.w1), torch.ones_like(state.w2)), args.events, check_hvp=False)
        self.assertEqual(routes.shape[0], args.events + 1)
        self.assertFalse(any('inner_hvp' in key for key in metrics))
        self.assertEqual(len([k for k in metrics if k.startswith('outer_grad:')]), 13)
        self.assertTrue(all(x is not None and torch.isfinite(x).all()
                            for k, x in metrics.items() if k.startswith('outer_grad:')))

    def test_two_event_meta_hvp_checks_all_parameters_on_cpu(self):
        args=case()
        args.check_meta_hvp=True
        result=verify.execute(args)
        self.assertEqual(result['status'],'pass',result.get('failed_checks'))
        self.assertTrue(result['candidate_meta_hvp_checked'])
        checks=result['candidate_vs_same_state_and_compute_dtype_eager']
        self.assertEqual(len([k for k in checks if k.startswith('outer_hvp:')]),13)
        self.assertTrue(all(v['passed'] for k,v in checks.items() if k.startswith('outer_hvp:')))

    def test_ambiguous_topk_returns_invalid_instead_of_passing(self):
        args = case()
        args.min_route_margin = 100.
        result = verify.execute(args)
        self.assertEqual(result['status'], 'invalid')
        self.assertNotIn('candidate_vs_same_state_and_compute_dtype_eager', result)

    def test_route_margin_uses_active_backend_projection(self):
        args = case()
        model = verify.make_model(args, torch.device('cpu'), torch.float64, 'emulated_native', None)
        data = verify.make_input(args, torch.device('cpu'), torch.float64)
        # This deliberately differs from model.router's real output: margin
        # must use the active backend's projection and not a Torch proxy.
        scores = torch.tensor([[9., 4., 2., 1.], [9., 4., 2., 1.]], dtype=torch.float64)
        with mock.patch.object(model, 'router_logits', return_value=scores) as active_projection:
            margin = verify.route_margin(model, data, args.events, 0.)
        self.assertEqual(active_projection.call_count, args.events + 1)
        self.assertEqual(margin['minimum'], 2.)

    def test_native_cuda_candidate_never_falls_back_on_cpu(self):
        args = case()
        args.backend = 'tilelang_native'
        args.compute_dtype = 'bfloat16'
        with self.assertRaisesRegex(RuntimeError, 'requires CUDA'):
            verify.execute(args)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                         'CUDA and TileLang required')
    def test_native_cuda_two_event_meta_hvp_candidate(self):
        args=case()
        args.device='cuda'; args.backend='tilelang_native'; args.dtype='float32'
        args.compute_dtype='bfloat16'; args.check_meta_hvp=True
        result=verify.execute(args)
        self.assertEqual(result['status'],'pass',result.get('failed_checks'))
        self.assertTrue(result['candidate_hvp_checked'])
        self.assertTrue(result['candidate_meta_hvp_checked'])


if __name__ == '__main__':
    unittest.main()
