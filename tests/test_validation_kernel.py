"""Device-status semantics; CUDA tests are skipped without TileLang/GPU."""
import importlib.util
import unittest
import torch

from sparse_ttt.backends.tilelang.validation_kernel import (
    INDEX_DUPLICATE, INDEX_RANGE, TRANSITION_ANY_VALID, TRANSITION_NONFINITE,
    TRANSITION_STALE, finite_sessions_status, indices_status, transition_status,
    validate_finite_sessions, validate_indices, validate_transition,
)
from sparse_ttt.backends.tilelang.state_io_kernel import selected_gather


class ValidationKernelTests(unittest.TestCase):
    def test_index_bits_integer_width_and_rows(self):
        for dtype in (torch.int32, torch.int64):
            a = torch.tensor([[1, 3], [3, 0]], dtype=dtype)
            self.assertEqual(indices_status(a, 4, backend='emulated').item(), 0)
            a[0, 1] = 1
            self.assertEqual(indices_status(a, 4, backend='emulated').item(), INDEX_DUPLICATE)
            a[1, 0] = -1
            self.assertEqual(indices_status(a, 4, backend='emulated').item(), INDEX_DUPLICATE | INDEX_RANGE)
            with self.assertRaisesRegex(ValueError, 'out of range'):
                validate_indices(a, 4, backend='emulated')
        # More than 32-bit range must be checked *before* any int32 cast.
        wide = torch.tensor([[2**32, 1]], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, 'out of range'):
            selected_gather(torch.zeros(1, 4, 2), wide, backend='emulated')

    def test_index_status_matches_bruteforce_random_rows(self):
        gen = torch.Generator().manual_seed(183)
        for _ in range(50):
            indices = torch.randint(-2, 7, (3, 4), generator=gen, dtype=torch.int64)
            expected = 0
            for row in indices.tolist():
                if any(x < 0 or x >= 5 for x in row): expected |= INDEX_RANGE
                if len(set(row)) != len(row): expected |= INDEX_DUPLICATE
            self.assertEqual(indices_status(indices, 5, backend='emulated').item(), expected)

    def test_transition_stale_nan_and_noop(self):
        v = torch.tensor([4, 8], dtype=torch.int64)
        old = torch.tensor([4, 7], dtype=torch.int64)
        active = torch.tensor([True, True])
        valid = torch.tensor([True, False])
        outcome = torch.tensor([[1., 2.], [float('nan'), float('inf')]])
        status = transition_status(v, old, active, valid, outcome, backend='emulated')
        self.assertEqual(status.item(), TRANSITION_ANY_VALID)
        self.assertTrue(validate_transition(v, old, active, valid, outcome, backend='emulated'))
        no_feedback = torch.zeros(2, dtype=torch.bool)
        self.assertFalse(validate_transition(v, old, active, no_feedback, outcome, backend='emulated'))
        both = torch.ones(2, dtype=torch.bool)
        status = transition_status(v, old, active, both, outcome, backend='emulated').item()
        self.assertEqual(status, TRANSITION_STALE | TRANSITION_NONFINITE | TRANSITION_ANY_VALID)
        with self.assertRaisesRegex(ValueError, 'stale'):
            validate_transition(v, old, active, both, outcome, backend='emulated')
        with self.assertRaisesRegex(ValueError, 'finite'):
            validate_transition(v, v, active, both, outcome, backend='emulated')

    def test_reject_inputs_without_gpu_fallback(self):
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            indices_status(torch.tensor([[0, 1]]), 4, backend='tilelang')
        with self.assertRaisesRegex(ValueError, 'int32/int64'):
            indices_status(torch.tensor([[0., 1.]]), 4, backend='emulated')
        with self.assertRaisesRegex(ValueError, 'K <='):
            indices_status(torch.tensor([[0, 1, 2]]), 2, backend='emulated')

    def test_nonfinite_valid_outcomes_are_all_rejected(self):
        v = torch.tensor([7], dtype=torch.int64)
        mask = torch.tensor([True])
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'finite'):
                    validate_transition(v, v, mask, mask, torch.tensor([[value]]), backend='emulated')
        self.assertTrue(validate_transition(v, v, mask, mask,
                                            torch.tensor([[torch.finfo(torch.float32).max]]), backend='emulated'))

    def test_finite_session_checks_active_only_for_two_or_three_inputs(self):
        active = torch.tensor([True, False, True])
        x = torch.tensor([[1., 2.], [float('nan'), 0.], [3., 4.]],dtype=torch.float64)
        y = torch.tensor([[2.], [float('inf')], [5.]],dtype=torch.float64)
        z = torch.tensor([[1., 1., 1.], [-float('inf'), 0., 0.], [2., 2., 2.]],dtype=torch.float64)
        for values in ((x, y), (x, y, z)):
            self.assertEqual(finite_sessions_status(active,*values,backend='emulated').item(),0)
            self.assertIsNone(validate_finite_sessions(active,*values,backend='emulated'))
            for index in range(len(values)):
                for value in (float('nan'), float('inf'), -float('inf')):
                    bad = list(values)
                    bad[index] = bad[index].clone()
                    bad[index][2,0] = value
                    with self.subTest(inputs=len(values),index=index,value=value):
                        self.assertEqual(finite_sessions_status(active,*bad,backend='emulated').item(),1)
                        with self.assertRaisesRegex(ValueError,'custom finite error'):
                            validate_finite_sessions(active,*bad,backend='emulated',message='custom finite error')

    def test_finite_checks_invalid_inputs_and_no_implicit_fallback(self):
        active = torch.ones(2,dtype=torch.bool)
        x = torch.ones(2,3)
        with self.assertRaisesRegex(ValueError,'two or three'):
            validate_finite_sessions(active,x,backend='emulated')
        with self.assertRaisesRegex(ValueError,r'\[B,D\]'):
            validate_finite_sessions(active,x,torch.ones(3,1),backend='emulated')
        with self.assertRaisesRegex(ValueError,'CUDA'):
            validate_finite_sessions(active,x,x,backend='tilelang')


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                     'CUDA and TileLang required; no GPU validation performed')
class ValidationCudaTests(unittest.TestCase):
    def test_cuda_status_against_eager_including_int64_overflow(self):
        for ids in (torch.tensor([[2**32, 1], [0, 0]], dtype=torch.int64),
                    torch.tensor([[3, 1], [0, 2]], dtype=torch.int64)):
            ids = ids.cuda()
            torch.testing.assert_close(indices_status(ids, 4, backend='tilelang'),
                                       indices_status(ids, 4, backend='eager'), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'out of range'):
            selected_gather(torch.ones(2,4,3,device='cuda'),
                            torch.tensor([[2**32,1],[0,2]],dtype=torch.int64,device='cuda'),
                            backend='tilelang')
        version = torch.tensor([1, 2], dtype=torch.int64, device='cuda')
        pending = torch.tensor([1, 1], dtype=torch.int64, device='cuda')
        active = torch.ones(2, dtype=torch.bool, device='cuda')
        feedback = torch.tensor([True, False], device='cuda')
        outcome = torch.tensor([[1., float('inf')], [float('nan'), 1.]], device='cuda')
        torch.testing.assert_close(transition_status(version, pending, active, feedback, outcome, backend='tilelang'),
                                   transition_status(version, pending, active, feedback, outcome, backend='eager'), rtol=0, atol=0)
        # These are separate cases: NaN comparisons must not be optimized away;
        # both infinity signs and the largest finite FP32 value matter.
        for value in (float('nan'), float('inf'), -float('inf'), torch.finfo(torch.float32).max):
            out = torch.full((2,1),value,device='cuda')
            torch.testing.assert_close(transition_status(version, version, active, active, out, backend='tilelang'),
                                       transition_status(version, version, active, active, out, backend='eager'),
                                       rtol=0, atol=0)
        # Check both static-arity variants and an inactive NaN-containing row.
        active = torch.tensor([True, False],device='cuda')
        x = torch.tensor([[1.,2.],[float('nan'),3.]],device='cuda')
        y = torch.tensor([[1.],[float('inf')]],device='cuda')
        z = torch.tensor([[2.,3.,4.],[-float('inf'),2.,3.]],device='cuda')
        for values in ((x,y),(x,y,z)):
            torch.testing.assert_close(finite_sessions_status(active,*values,backend='tilelang'),
                                       finite_sessions_status(active,*values,backend='eager'),rtol=0,atol=0)
            for value in (float('nan'),float('inf'),-float('inf'),torch.finfo(torch.float32).max):
                bad = list(values)
                bad[-1] = bad[-1].clone()
                bad[-1][0,0] = value
                torch.testing.assert_close(finite_sessions_status(active,*bad,backend='tilelang'),
                                           finite_sessions_status(active,*bad,backend='eager'),rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
