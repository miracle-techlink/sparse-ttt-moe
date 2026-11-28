"""State I/O calculus checks, CPU emulation; not a CUDA validation."""
import importlib.util
import unittest
from unittest.mock import patch
import torch
from sparse_ttt.backends.tilelang.state_io_kernel import (selected_gather, selected_scatter,
    selected_gather_pair, selected_scatter_pair)


class StateIOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55)
        torch.set_num_threads(1)
        self.idx=torch.tensor([[2,0],[0,3]],dtype=torch.int64)
        self.active=torch.tensor([True,False])

    def test_correctness_session_mask_nan_and_vjp(self):
        state=torch.randn(2,4,3,5,dtype=torch.double,requires_grad=True)
        values=torch.randn(2,2,3,5,dtype=torch.double,requires_grad=True)
        values.data[1].fill_(float('nan'))
        y=selected_scatter(state,self.idx,values,self.active,backend='emulated')
        self.assertTrue(torch.equal(y[1],state[1]))
        self.assertTrue(torch.equal(y[0,2],values[0,0]))
        self.assertTrue(torch.equal(y[0,0],values[0,1]))
        self.assertTrue(torch.isfinite(y).all())
        dstate,dvalues=torch.autograd.grad(y.sum(),(state,values))
        self.assertEqual(dstate[0,2].abs().sum().item(),0)
        self.assertEqual(dstate[0,0].abs().sum().item(),0)
        self.assertTrue(torch.equal(dstate[1],torch.ones_like(dstate[1])))
        self.assertTrue(torch.equal(dvalues[1],torch.zeros_like(dvalues[1])))

    def test_gather_scatter_gradcheck_and_double_backward(self):
        state=torch.randn(2,4,5,3,dtype=torch.double).transpose(-1,-2).requires_grad_()
        values=torch.randn(2,2,5,3,dtype=torch.double).transpose(-1,-2).requires_grad_()
        gather=lambda s: selected_gather(s,self.idx,backend='emulated')
        scatter=lambda s,v: selected_scatter(s,self.idx,v,self.active,backend='emulated')
        self.assertFalse(state.is_contiguous())
        self.assertTrue(torch.autograd.gradcheck(gather,(state,)))
        self.assertTrue(torch.autograd.gradgradcheck(gather,(state,)))
        self.assertTrue(torch.autograd.gradcheck(scatter,(state,values)))
        self.assertTrue(torch.autograd.gradgradcheck(scatter,(state,values)))
        torch.testing.assert_close(gather(state),selected_gather(state,self.idx,backend='eager'))

    def test_reject_bad_inputs_and_never_fallback(self):
        s=torch.ones(2,4,3); val=torch.ones(2,2,3)
        with self.assertRaisesRegex(ValueError,'unique'):
            selected_scatter(s,torch.tensor([[0,0],[1,2]]),val,backend='emulated')
        with self.assertRaisesRegex(ValueError,'out of range'):
            selected_gather(s,torch.tensor([[0,4],[1,2]]),backend='emulated')
        with self.assertRaisesRegex(ValueError,'CUDA'):
            selected_gather(s,self.idx,backend='tilelang')

    def test_invalid_lane_nan_state_stays_local(self):
        state = torch.randn(2,4,3,dtype=torch.double,requires_grad=True)
        values = torch.randn(2,2,3,dtype=torch.double,requires_grad=True)
        state.data[1].fill_(float('nan'))
        values.data[1].fill_(float('nan'))
        out=selected_scatter(state,self.idx,values,self.active,backend='emulated')
        self.assertTrue(torch.isfinite(out[0]).all())
        self.assertTrue(torch.isnan(out[1]).all())
        gradients=torch.autograd.grad(out[0].sum(),(state,values))
        self.assertTrue(all(torch.isfinite(x).all() for x in gradients))
        self.assertEqual(gradients[1][1].count_nonzero().item(),0)

    def test_paired_state_io_checks_once_and_matches_single_ops(self):
        from sparse_ttt.backends.tilelang.validation_kernel import validate_indices
        s1=torch.randn(2,4,3,5,dtype=torch.double,requires_grad=True)
        s2=torch.randn(2,4,5,3,dtype=torch.double,requires_grad=True)
        v1=torch.randn(2,2,3,5,dtype=torch.double,requires_grad=True)
        v2=torch.randn(2,2,5,3,dtype=torch.double,requires_grad=True)
        with patch('sparse_ttt.backends.tilelang.validation_kernel.validate_indices', wraps=validate_indices) as check:
            a=selected_gather_pair(s1,s2,self.idx,backend='emulated')
            self.assertEqual(check.call_count,1)
            b=selected_scatter_pair(s1,s2,self.idx,v1,v2,self.active,backend='emulated')
            self.assertEqual(check.call_count,2)
        refs=(selected_gather(s1,self.idx,backend='emulated'),selected_gather(s2,self.idx,backend='emulated'),
              selected_scatter(s1,self.idx,v1,self.active,backend='emulated'),selected_scatter(s2,self.idx,v2,self.active,backend='emulated'))
        for actual,expected in zip((*a,*b),refs):
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        args=(s1,s2,v1,v2)
        actual_grad=torch.autograd.grad(sum(x.square().sum() for x in (*a,*b)),args,create_graph=True)
        ref_grad=torch.autograd.grad(sum(x.square().sum() for x in refs),args,create_graph=True)
        actual_hvp=torch.autograd.grad(sum(x.sum() for x in actual_grad),args)
        ref_hvp=torch.autograd.grad(sum(x.sum() for x in ref_grad),args)
        for x,y in zip((*actual_grad,*actual_hvp),(*ref_grad,*ref_hvp)):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
        with self.assertRaisesRegex(ValueError,'unique'):
            selected_gather_pair(s1,s2,torch.tensor([[0,0],[1,2]]),backend='emulated')
        with self.assertRaisesRegex(ValueError,'same sessions and experts'):
            selected_gather_pair(s1,s2[:,:3],self.idx,backend='emulated')


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang'), 'CUDA and TileLang required')
class StateIOCudaTests(unittest.TestCase):
    def test_cuda_paired_state_io(self):
        torch.manual_seed(57)
        s1=torch.randn(2,4,3,5,device='cuda',requires_grad=True)
        s2=torch.randn(2,4,5,3,device='cuda',requires_grad=True)
        v1=torch.randn(2,2,3,5,device='cuda',requires_grad=True)
        v2=torch.randn(2,2,5,3,device='cuda',requires_grad=True)
        idx=torch.tensor([[2,0],[0,3]],device='cuda')
        active=torch.tensor([True,False],device='cuda')
        def run(backend):
            out=selected_scatter_pair(s1,s2,idx,v1,v2,active,backend=backend)
            read=selected_gather_pair(*out,idx,backend=backend)
            grad=torch.autograd.grad(sum(x.square().sum() for x in read),(s1,s2,v1,v2),create_graph=True)
            hvp=torch.autograd.grad(sum(x.sum() for x in grad),(s1,s2,v1,v2))
            return (*out,*read,*grad,*hvp)
        for a,b in zip(run('eager'),run('tilelang')):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_cuda_forward_vjp(self):
        torch.manual_seed(56)
        state=torch.randn(2,4,3,5,device='cuda',requires_grad=True)
        values=torch.randn(2,2,3,5,device='cuda',requires_grad=True)
        idx=torch.tensor([[2,0],[0,3]],device='cuda')
        active=torch.tensor([True,False],device='cuda')
        def run(backend):
            y=selected_scatter(state,idx,values,active,backend=backend)
            z=selected_gather(y,idx,backend=backend)
            loss=(z*z).sum()
            return y,z,torch.autograd.grad(loss,(state,values),create_graph=True)
        a=run('eager'); b=run('tilelang')
        for x,y in zip((a[0],a[1],*a[2]),(b[0],b[1],*b[2])):
            torch.testing.assert_close(x,y,rtol=0,atol=0)
