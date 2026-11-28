"""CPU calculus tests and explicit, separately skipped CUDA kernel checks."""
import importlib.util
import unittest

import torch

from sparse_ttt.backends.tilelang import expert_read, routed_bmm


class EmulatedAutogradTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bmm_gradcheck_and_gradgradcheck_noncontiguous(self):
        torch.manual_seed(12)
        a = torch.randn(2, 3, 2, dtype=torch.float64).transpose(1, 2).requires_grad_()
        b = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
        op = lambda x, y: routed_bmm(x, y, backend="emulated")
        self.assertTrue(torch.autograd.gradcheck(op, (a, b)))
        self.assertTrue(torch.autograd.gradgradcheck(op, (a, b)))

    def test_expert_forward_and_meta_match_native(self):
        torch.manual_seed(9)
        q = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        w1 = torch.randn(2, 2, 3, 4, dtype=torch.float64, requires_grad=True)
        w2 = torch.randn(2, 2, 4, 3, dtype=torch.float64, requires_grad=True)
        gates = torch.rand(2, 2, dtype=torch.float64, requires_grad=True)
        args = (q, w1, w2, gates)

        def ref(a, x, y, g):
            h = torch.tanh(torch.einsum("bd,bkdh->bkh", a, x))
            return (torch.einsum("bkh,bkhd->bkd", h, y) * g.unsqueeze(-1)).sum(1)

        def evaluate(fn):
            y = fn(*args)
            first = torch.autograd.grad(y.square().sum(), args, create_graph=True)
            second = torch.autograd.grad(sum(v.square().sum() for v in first), args)
            return (y, *first, *second)

        gold = evaluate(ref)
        actual = evaluate(lambda *x: expert_read(*x, backend="emulated"))
        for a, b in zip(gold, actual):
            torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)

    def test_physical_layout_dispatch_and_nonzero_offset(self):
        from sparse_ttt.backends.tilelang.matmul_kernel import _physical_layout
        base=torch.randn(3,5,7)[1:]
        self.assertGreater(base.storage_offset(),0)
        plain,trans=_physical_layout(base)
        self.assertFalse(trans)
        self.assertEqual(plain.data_ptr(),base.data_ptr())
        view=base.transpose(1,2)
        physical,trans=_physical_layout(view)
        self.assertTrue(trans)
        self.assertTrue(physical.is_contiguous())
        self.assertEqual(physical.data_ptr(),view.data_ptr())
        torch.testing.assert_close(physical.transpose(1,2),view)
        arbitrary=base[:,:,::2]
        physical,trans=_physical_layout(arbitrary)
        self.assertFalse(trans)
        self.assertTrue(physical.is_contiguous())
        self.assertNotEqual(physical.data_ptr(),arbitrary.data_ptr())
        torch.testing.assert_close(physical,arbitrary)
        expanded=base[:1].expand(3,-1,-1)
        physical,trans=_physical_layout(expanded)
        self.assertFalse(trans)
        self.assertTrue(physical.is_contiguous())
        torch.testing.assert_close(physical,expanded)
        # A transpose involving a size-one dimension can be considered
        # contiguous in its logical shape. It must be read in that shape.
        singleton=torch.randn(2,1,7).transpose(1,2)
        physical,trans=_physical_layout(singleton)
        self.assertFalse(trans)
        torch.testing.assert_close(physical,singleton)

    def test_tilelang_never_falls_back_on_cpu(self):
        a = torch.randn(1, 2, 3)
        b = torch.randn(1, 3, 4)
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            routed_bmm(a, b)

    def test_invalid_input_types_are_rejected(self):
        for dtype in (torch.int64, torch.bool, torch.complex64):
            a = torch.ones(1, 2, 3, dtype=dtype)
            b = torch.ones(1, 3, 4, dtype=dtype)
            with self.assertRaisesRegex(ValueError, "real floating-point"):
                routed_bmm(a, b, backend="emulated")


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("tilelang"),
                     "CUDA and TileLang required; no A100 result was obtained")
class TileLangCudaTests(unittest.TestCase):
    def test_bmm_tile_boundaries(self):
        # Irregular dimensions exercise zero-filled out-of-bounds shared loads
        # and masked stores. Ones catch uninitialised lanes in the K tail;
        # random values separately expose route and tile indexing errors.
        from sparse_ttt.backends.tilelang.matmul_kernel import tilelang_bmm
        torch.manual_seed(106)
        for dtype in (torch.float16, torch.bfloat16):
            for m, k, n in ((1, 7, 9), (17, 33, 65), (16, 32, 64)):
                for constant in (True, False):
                    with self.subTest(dtype=dtype, shape=(m, k, n), constant=constant):
                        make = torch.ones if constant else torch.randn
                        a = make((2, m, k), dtype=dtype, device="cuda")
                        b = make((2, k, n), dtype=dtype, device="cuda")
                        actual = tilelang_bmm(a, b)
                        expected = torch.bmm(a, b)
                        self.assertTrue(actual.is_contiguous())
                        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.02, atol=0.02)

    def test_transpose_layouts_odd_offset_and_double_backward(self):
        from sparse_ttt.backends.tilelang.matmul_kernel import _physical_layout
        torch.manual_seed(904)
        for dtype in (torch.float16,torch.bfloat16):
            for m,k,n in ((17,33,65),(1,7,9)):
                for trans_a in (False,True):
                    for trans_b in (False,True):
                        with self.subTest(dtype=dtype,shape=(m,k,n),trans_a=trans_a,trans_b=trans_b):
                            def operand(rows,cols,trans):
                                # Slice a larger allocation to exercise nonzero storage offset.
                                shape=(3,cols,rows) if trans else (3,rows,cols)
                                result=torch.randn(shape,device='cuda',dtype=dtype)[1:]
                                if trans: result=result.transpose(1,2)
                                self.assertGreater(result.storage_offset(),0)
                                return result.detach().requires_grad_()
                            a,b=operand(m,k,trans_a),operand(k,n,trans_b)
                            for x in (a,b):
                                physical,_=_physical_layout(x)
                                self.assertEqual(physical.data_ptr(),x.data_ptr())
                            probes=(torch.randn_like(a),torch.randn_like(b))
                            def evaluate(op):
                                y=op(a,b)
                                first=torch.autograd.grad(y.float().square().mean(),(a,b),create_graph=True)
                                second=torch.autograd.grad(sum((g.float()*v.float()).sum()
                                                               for g,v in zip(first,probes)),(a,b))
                                return y,*first,*second
                            ref=evaluate(torch.bmm)
                            actual=evaluate(routed_bmm)
                            for expected,got in zip(ref,actual):
                                self.assertTrue(torch.isfinite(got).all())
                                torch.testing.assert_close(got.float(),expected.float(),rtol=0.1,atol=0.025)

    def test_general_strides_fallback(self):
        torch.manual_seed(900)
        for dtype in (torch.float16,torch.bfloat16):
            a=torch.randn(2,17,66,device='cuda',dtype=dtype)[:,:,::2].requires_grad_()
            b=torch.randn(2,33,65,device='cuda',dtype=dtype).requires_grad_()
            self.assertFalse(a.is_contiguous())
            self.assertFalse(a.transpose(1,2).is_contiguous())
            def evaluate(op):
                y=op(a,b)
                grad=torch.autograd.grad(y.float().square().mean(),(a,b),create_graph=True)
                hess=torch.autograd.grad(sum(g.float().sum() for g in grad),(a,b))
                return y,*grad,*hess
            for got,expected in zip(evaluate(routed_bmm),evaluate(torch.bmm)):
                torch.testing.assert_close(got.float(),expected.float(),rtol=0.1,atol=0.025)

    def test_forward_backward_and_double_backward(self):
        # Smoke dimensions test non-multiples of native tile sizes, as well as
        # CUDA dispatch and higher-order graph. This is not a perf benchmark.
        torch.manual_seed(25)
        a = torch.randn(2, 5, 7, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        b = torch.randn(2, 7, 9, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        args = (a, b)

        def evaluate(op):
            y = op(a, b)
            loss = y.float().square().mean()
            first = torch.autograd.grad(loss, args, create_graph=True)
            loss2 = sum(g.float().square().mean() for g in first)
            second = torch.autograd.grad(loss2, args)
            return (y, *first, *second)

        ref = evaluate(torch.bmm)
        candidate = evaluate(routed_bmm)
        for expected, actual in zip(ref, candidate):
            torch.testing.assert_close(expected.float(), actual.float(), rtol=0.1, atol=0.02)


if __name__ == "__main__":
    unittest.main(verbosity=2)
