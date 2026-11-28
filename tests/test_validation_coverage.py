"""Ensure synthetic verification covers the final read and all parameters."""
import importlib.util
from pathlib import Path
import unittest

import torch


path = Path(__file__).resolve().parents[1] / 'benchmarks' / 'verify_a100.py'
spec = importlib.util.spec_from_file_location('ttt_verify', path)
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class VerificationCoverageTests(unittest.TestCase):
    def test_all_parameter_grads_and_final_read_route_are_checked(self):
        torch.manual_seed(123)
        model = verify.SparseTTTLayer(width=4, hidden=5, experts=3, topk=2,
                                      sensor_dim=2, backend='eager').double()
        verify.force_stable_router(model)
        data = {'context': torch.tensor([[3., 0, 0, 0], [0, 3., 0, 0]], dtype=torch.float64),
                'action': torch.randn(2, 4, dtype=torch.float64),
                'outcome': torch.randn(2, 2, dtype=torch.float64),
                'noise': torch.randn(2, 4, dtype=torch.float64),
                'action_target': torch.randn(2, 4, dtype=torch.float64),
                'active': torch.ones(2, dtype=torch.bool)}
        state = model.initial_state(2)
        probes = (torch.ones_like(state.w1), torch.ones_like(state.w2))
        routes, metrics = verify.metrics_case(model, data, 2, probes, 2)
        self.assertEqual(routes.shape[0], 3)  # two writes and final read
        self.assertEqual({k.removeprefix('outer_grad:') for k in metrics if k.startswith('outer_grad:')},
                         {name for name, _ in model.named_parameters()})
        margins = verify.route_margin(model, data, 2, 0.0)
        self.assertEqual(len(margins['values_per_event_session']), 3)

    def test_nonfinite_actual_router_logits_are_invalid_even_when_k_equals_e(self):
        for k in (1, 3):
            model = verify.SparseTTTLayer(width=4,hidden=5,experts=3,topk=k,
                                          sensor_dim=2,backend='emulated_native').double()
            with torch.no_grad():
                model.router.bias[0] = float('nan')
            result = verify.route_margin(model, {'context': torch.ones(2,4,dtype=torch.float64)}, 2, 0.0)
            self.assertFalse(result['valid'])
            self.assertIn('nonfinite',result['reason'])


if __name__ == '__main__':
    unittest.main()
