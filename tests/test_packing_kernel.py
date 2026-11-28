"""Session mask/feedback packing CPU semantics and optional CUDA checks."""
import importlib.util
import unittest
import torch

from sparse_ttt.backends.tilelang.packing_kernel import (
    mask_session, mask_physical_inputs, pack_target_valid, cast_float, combine_valid,
    cast_indices_int32, cast_mask_int32,
)


class PackingCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_mask_gradcheck_gradgradcheck_noncontiguous(self):
        torch.manual_seed(122)
        x=torch.randn(2,4,3,dtype=torch.float64).transpose(1,2).requires_grad_()
        self.assertFalse(x.is_contiguous())
        valid=torch.tensor([True,False])
        op=lambda a: mask_session(a,valid,backend='emulated')
        self.assertTrue(torch.autograd.gradcheck(op,(x,)))
        self.assertTrue(torch.autograd.gradgradcheck(op,(x,)))

    def test_invalid_nan_does_not_affect_values_or_derivatives(self):
        x=torch.randn(2,3,dtype=torch.float64)
        x[1]=float('nan')
        x.requires_grad_()
        valid=torch.tensor([True,False])
        out=mask_session(x,valid,backend='emulated')
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out[1],torch.zeros_like(out[1]),rtol=0,atol=0)
        grad,=torch.autograd.grad(out.square().sum(),(x,),create_graph=True)
        hess,=torch.autograd.grad(grad.sum(),(x,))
        for result in (grad,hess):
            self.assertTrue(torch.isfinite(result).all())
            torch.testing.assert_close(result[1],torch.zeros_like(result[1]),rtol=0,atol=0)

    def test_pack_stop_gradient_and_mask(self):
        target=torch.tensor([[1.,2.],[float('nan'),float('nan')]],dtype=torch.float64,requires_grad=True)
        valid=torch.tensor([True,False])
        for backend in ('eager','emulated'):
            packed=pack_target_valid(target,valid,backend=backend)
            self.assertFalse(packed.requires_grad)
            torch.testing.assert_close(packed,torch.tensor([[1.,2.,1.],[0.,0.,0.]],dtype=torch.float64))

    def test_pack_and_validity_with_noncontiguous_inputs(self):
        target=torch.arange(12,dtype=torch.float64).reshape(3,4).transpose(0,1)
        active=torch.tensor([True,False,True,False,True,False,False,False])[::2]
        feedback=torch.tensor([True,False,False,False,True,False,True,False])[::2]
        self.assertFalse(target.is_contiguous())
        self.assertFalse(active.is_contiguous())
        valid=combine_valid(active,feedback,backend='emulated')
        torch.testing.assert_close(valid,active & feedback)
        packed=pack_target_valid(target,valid,backend='emulated')
        expected=torch.cat((torch.where(valid[:,None],target,torch.zeros_like(target)),
                            valid[:,None].to(target.dtype)),dim=1)
        torch.testing.assert_close(packed,expected)
        with self.assertRaisesRegex(ValueError,'bool'):
            combine_valid(active,feedback.to(torch.int32),backend='emulated')
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            combine_valid(active,feedback)

    def test_four_inputs_are_masked_and_sessions_remain_independent(self):
        torch.manual_seed(3)
        q=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        a=torch.randn(2,2,3,4,dtype=torch.float64,requires_grad=True)
        b=torch.randn(2,2,4,3,dtype=torch.float64,requires_grad=True)
        gates=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
        valid=torch.tensor([True,False])
        out=mask_physical_inputs(q,a,b,gates,valid,backend='emulated')
        for original,masked in zip((q,a,b,gates),out):
            torch.testing.assert_close(masked[0],original[0])
            torch.testing.assert_close(masked[1],torch.zeros_like(masked[1]))
        grads=torch.autograd.grad(sum(t.square().sum() for t in out),(q,a,b,gates))
        for grad in grads:
            torch.testing.assert_close(grad[1],torch.zeros_like(grad[1]))

    def test_fused_physical_mask_gradcheck_and_partial_use(self):
        torch.manual_seed(31)
        inputs=(torch.randn(2,2,dtype=torch.float64,requires_grad=True),
                torch.randn(2,1,2,3,dtype=torch.float64,requires_grad=True),
                torch.randn(2,1,3,2,dtype=torch.float64,requires_grad=True),
                torch.randn(2,1,dtype=torch.float64,requires_grad=True))
        valid=torch.tensor([True,False])
        op=lambda *v: mask_physical_inputs(*v,valid,backend='emulated')
        self.assertTrue(torch.autograd.gradcheck(op,inputs))
        self.assertTrue(torch.autograd.gradgradcheck(op,inputs))
        # Unused outputs arrive as materialized zero gradients; they remain
        # safe and differentiable through the fused self-adjoint mask.
        mixed=(inputs[0],*(x.detach() for x in inputs[1:]))
        out=op(*mixed)
        self.assertEqual([x.requires_grad for x in out],[True,False,False,False])
        grad,=torch.autograd.grad(out[0].square().sum(),inputs[0],create_graph=True)
        hess,=torch.autograd.grad(grad.sum(),inputs[0])
        torch.testing.assert_close(hess,2*valid[:,None].expand_as(inputs[0]).double())

    def test_no_silent_tilelang_cpu_fallback_and_input_validation(self):
        x=torch.ones(2,3)
        valid=torch.ones(2,dtype=torch.bool)
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            mask_session(x,valid)
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            pack_target_valid(x,valid)
        with self.assertRaisesRegex(ValueError,'bool'):
            mask_session(x,valid.to(torch.int32),backend='emulated')

    def test_cast_values_and_two_derivatives_match_torch(self):
        torch.manual_seed(97)
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                x=torch.randn(3,4,dtype=torch.float32).transpose(0,1).requires_grad_()
                def evaluate(fn):
                    y=fn(fn(x,dtype),torch.float32)
                    grad,=torch.autograd.grad(y.square().sum(),(x,),create_graph=True)
                    hess,=torch.autograd.grad(grad.sum(),(x,))
                    return y,grad,hess
                ref=evaluate(lambda t,dt: t.to(dt))
                actual=evaluate(lambda t,dt: cast_float(t,dt,backend='emulated'))
                for a,b in zip(ref,actual):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_cast_special_values_and_validation(self):
        x=torch.tensor([0.,-0.,float('inf'),float('-inf'),float('nan')],dtype=torch.float32)
        for dtype in (torch.float16,torch.bfloat16):
            got=cast_float(x,dtype,backend='emulated')
            torch.testing.assert_close(got,x.to(dtype),rtol=0,atol=0,equal_nan=True)
            self.assertEqual(bool(torch.signbit(got[1])),True)
        with self.assertRaisesRegex(ValueError,'nonempty'):
            cast_float(torch.empty(0),torch.bfloat16,backend='emulated')
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            cast_float(torch.ones(2),torch.bfloat16)

    def test_metadata_cast_requires_validation_and_preserves_noncontiguous(self):
        ids=torch.tensor([[0,2],[1,3],[2,0]],dtype=torch.int64).transpose(0,1)
        mask=torch.tensor([True,False,False,True,True,False],dtype=torch.bool)[::2]
        self.assertFalse(ids.is_contiguous())
        self.assertFalse(mask.is_contiguous())
        with self.assertRaisesRegex(ValueError,'range-validated'):
            cast_indices_int32(ids,backend='emulated')
        converted=cast_indices_int32(ids,validated=True,backend='emulated')
        torch.testing.assert_close(converted,ids.to(torch.int32))
        torch.testing.assert_close(cast_mask_int32(mask,backend='emulated'),mask.to(torch.int32))
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            cast_indices_int32(ids,validated=True)
        with self.assertRaisesRegex(ValueError,'requires CUDA'):
            cast_mask_int32(mask)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'),
                     'CUDA and TileLang are required; no A100 result obtained')
class PackingCudaTests(unittest.TestCase):
    def test_mask_pack_and_higher_order_against_torch(self):
        torch.manual_seed(13)
        x=torch.randn(3,5,7,device='cuda',dtype=torch.float32).transpose(1,2).requires_grad_()
        valid=torch.tensor([True,False,True],device='cuda')
        target=torch.randn(3,9,device='cuda')
        target[1]=float('nan')
        out=mask_session(x,valid)
        ref=torch.where(valid[:,None,None],x,torch.zeros_like(x))
        torch.testing.assert_close(out,ref)
        packed=pack_target_valid(target,valid)
        refpack=pack_target_valid(target,valid,backend='eager')
        torch.testing.assert_close(packed,refpack)
        g,=torch.autograd.grad(out.square().sum(),(x,),create_graph=True)
        h,=torch.autograd.grad(g.sum(),(x,))
        torch.testing.assert_close(g,2*ref)
        torch.testing.assert_close(h,2*valid[:,None,None].expand_as(x).float())

    def test_fused_physical_mask_values_and_two_derivatives(self):
        torch.manual_seed(43)
        # Non-multiple tail sizes and noncontiguous tensors exercise edge and
        # materialization logic. Invalid session NaNs must never leak.
        tensors=[torch.randn(2,5,device='cuda'),
                 torch.randn(2,2,7,5,device='cuda').transpose(2,3),
                 torch.randn(2,2,5,7,device='cuda').transpose(2,3),
                 torch.randn(2,2,device='cuda')]
        for t in tensors: t[1]=float('nan')
        valid=torch.tensor([True,False],device='cuda')
        def evaluate(backend):
            args=[t.detach().requires_grad_() for t in tensors]
            out=mask_physical_inputs(*args,valid,backend=backend)
            first=torch.autograd.grad(sum(y.square().sum() for y in out),args,create_graph=True)
            second=torch.autograd.grad(sum(g.sum() for g in first),args)
            return out,first,second
        expected=evaluate('eager')
        actual=evaluate('tilelang')
        for group,reference in zip(actual,expected):
            for left,right in zip(group,reference):
                self.assertTrue(torch.isfinite(left).all())
                torch.testing.assert_close(left,right,rtol=0,atol=0)

    def test_cast_value_and_first_second_derivatives(self):
        torch.manual_seed(81)
        for dtype in (torch.float16,torch.bfloat16):
            with self.subTest(dtype=dtype):
                x=torch.randn(3,5,device='cuda').transpose(0,1).requires_grad_()
                def evaluate(fn):
                    y=fn(fn(x,dtype),torch.float32)
                    grad,=torch.autograd.grad(y.square().sum(),(x,),create_graph=True)
                    hess,=torch.autograd.grad(grad.sum(),(x,))
                    return y,grad,hess
                expected=evaluate(lambda t,dt:t.to(dt))
                got=evaluate(lambda t,dt:cast_float(t,dt))
                for left,right in zip(expected,got):
                    torch.testing.assert_close(left,right,rtol=0,atol=0)

    def test_validity_and_noncontiguous_target(self):
        target=torch.arange(12,device='cuda',dtype=torch.float32).reshape(3,4).transpose(0,1)
        active=torch.tensor([True,False,True,False,True,False,False,False],device='cuda')[::2]
        feedback=torch.tensor([True,False,False,False,True,False,True,False],device='cuda')[::2]
        valid=combine_valid(active,feedback)
        torch.testing.assert_close(valid,active & feedback)
        torch.testing.assert_close(pack_target_valid(target,valid),
                                   pack_target_valid(target,valid,backend='eager'))

    def test_metadata_conversion(self):
        ids=torch.tensor([[0,2],[1,3],[2,0]],device='cuda',dtype=torch.int64).transpose(0,1)
        mask=torch.tensor([True,False,False,True,True,False],device='cuda',dtype=torch.bool)[::2]
        torch.testing.assert_close(cast_indices_int32(ids,validated=True),ids.to(torch.int32))
        torch.testing.assert_close(cast_mask_int32(mask),mask.to(torch.int32))


if __name__ == '__main__':
    unittest.main()
