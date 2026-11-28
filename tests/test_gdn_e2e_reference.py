"""Small differentiability and semantics checks for routed GDN reference."""
import unittest
import torch

from sparse_ttt.integrations.gdn_e2e_reference import (
    gdn_read, gated_delta_update, gradient_state_update, NativeGDNEventProjector,
)


class GDNReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7815)
        self.dtype = torch.float64

    def rand(self,*shape):
        return torch.randn(*shape,dtype=self.dtype)

    def test_budget_matches_ttt_bank(self):
        self.assertEqual(32*256*256, 32*(128*256 + 256*128))
        self.assertEqual(32*256*256*4,8*1024*1024)

    def test_routed_read_matches_explicit_session_expert_loop(self):
        b,t,e,d,h,k=2,3,4,2,3,2
        q=self.rand(b,t,d);state=self.rand(b,e,h,h)
        inp=self.rand(h,d);out=self.rand(d,h)
        indices=torch.tensor([[[0,2],[1,3],[2,3]],[[1,3],[0,2],[1,2]]])
        gates=self.rand(b,t,k)
        actual=gdn_read(q,indices,gates,state,inp,out)
        rows=[]
        for bi in range(b):
            tokens=[]
            for ti in range(t):
                query=inp @ q[bi,ti]
                v=sum(gates[bi,ti,j]*(query @ state[bi,indices[bi,ti,j]]) for j in range(k))
                tokens.append(out @ v)
            rows.append(torch.stack(tokens))
        torch.testing.assert_close(actual,torch.stack(rows))

    def test_read_first_and_second_gradients(self):
        q=self.rand(1,2,2).requires_grad_()
        s=self.rand(1,3,2,2).requires_grad_()
        g=self.rand(1,2,2).requires_grad_()
        inp=self.rand(2,2).requires_grad_();out=self.rand(2,2).requires_grad_()
        idx=torch.tensor([[[0,1],[1,2]]])
        f=lambda q,g,s,inp,out:gdn_read(q,idx,g,s,inp,out)
        self.assertTrue(torch.autograd.gradcheck(f,(q,g,s,inp,out)))
        self.assertTrue(torch.autograd.gradgradcheck(f,(q,g,s,inp,out)))

    def test_routed_delta_sequential_feedback_and_mask(self):
        b,t,e,h,k=2,3,3,2,2
        state=self.rand(b,e,h,h);keys=self.rand(b,t,h);values=self.rand(b,t,h)
        idx=torch.tensor([[[0,1],[1,2],[0,2]],[[1,2],[0,1],[0,2]]])
        alpha=torch.sigmoid(self.rand(b,t,k)); beta=torch.sigmoid(self.rand(b,t,k))
        valid=torch.tensor([[True,False,True],[True,True,False]])
        # Invalid tokens carry completely unusable input and route values.
        idx=idx.clone();idx[~valid]=123
        keys=keys.clone();keys[~valid]=float('nan')
        values=values.clone();values[~valid]=float('nan')
        alpha=alpha.clone();alpha[~valid]=float('nan')
        beta=beta.clone();beta[~valid]=float('nan')
        original=state.clone()
        actual=gated_delta_update(state,keys,values,idx,alpha,beta,valid)
        expected=state.clone()
        for ti in range(t):
            for bi in range(b):
                if not valid[bi,ti]: continue
                for ri in range(k):
                    ei=idx[bi,ti,ri]
                    s=alpha[bi,ti,ri]*expected[bi,ei]
                    error=values[bi,ti]-keys[bi,ti]@s
                    expected[bi,ei]=s+beta[bi,ti,ri]*torch.outer(keys[bi,ti],error)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(state,original)  # pure, no in-place bank update

    def test_delta_first_and_second_gradients(self):
        s=self.rand(1,3,2,2).requires_grad_()
        k=self.rand(1,2,2).requires_grad_();v=self.rand(1,2,2).requires_grad_()
        a=self.rand(1,2,2).requires_grad_();be=self.rand(1,2,2).requires_grad_()
        idx=torch.tensor([[[0,1],[1,2]]])
        f=lambda s,k,v,a,be:gated_delta_update(s,k,v,idx,a,be)
        self.assertTrue(torch.autograd.gradcheck(f,(s,k,v,a,be)))
        self.assertTrue(torch.autograd.gradgradcheck(f,(s,k,v,a,be)))

    def test_linear_e2e_update_retains_meta_gradient(self):
        state=self.rand(1,2,2,2).requires_grad_()
        p=self.rand(2,2).requires_grad_()
        idx=torch.tensor([[[0,1]]]);g=torch.tensor([[[.3,.7]]],dtype=self.dtype)
        q=self.rand(1,1,2)
        loss=(gdn_read(q,idx,g,state,p,p)-.3).square().mean()
        after=gradient_state_update(loss,state,lr=.1,create_graph=True)
        outer=(gdn_read(q,idx,g,after,p,p)+.7).square().mean()
        gs,gp=torch.autograd.grad(outer,(state,p))
        self.assertTrue(torch.isfinite(gs).all() and torch.isfinite(gp).all())
        self.assertGreater(gs.norm().item(),0.)
        self.assertGreater(gp.norm().item(),0.)

    def test_native_event_feedback_path_meta_and_stopgradient(self):
        projector=NativeGDNEventProjector(d=2,feedback_dim=2,h=3,experts=3).double()
        state=self.rand(1,3,3,3).requires_grad_()
        query=self.rand(1,2,2).requires_grad_()
        feedback=self.rand(1,2,2).requires_grad_()
        mask=torch.tensor([[[True,False],[False,False]]])
        indices=torch.tensor([[[0,2],[123,123]]])
        gates=self.rand(1,2,2).requires_grad_()
        valid=torch.tensor([[True,True]])
        after=projector.write(state,query,feedback,mask,indices,gates,valid)
        self.assertTrue(torch.isfinite(after).all())
        # Expert 1 was not selected; the invalid token cannot change anything.
        torch.testing.assert_close(after[:,1],state[:,1])
        loss=after.square().mean()
        leaves=(state,query,feedback,gates,*projector.parameters())
        gradients=torch.autograd.grad(loss,leaves,allow_unused=True,create_graph=True)
        self.assertIsNone(gradients[2])  # real measurements are constants
        for grad in gradients[:2]+gradients[3:]:
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
        # Derivative through an actual native write remains available to outer loss.
        second,=torch.autograd.grad(gradients[1].square().sum(),query)
        self.assertTrue(torch.isfinite(second).all())
        self.assertGreater(second.norm().item(),0.)

    def test_native_event_masks_nan_and_requires_time_alignment(self):
        projector=NativeGDNEventProjector(d=2,feedback_dim=2,h=3,experts=3).double()
        state=self.rand(1,3,3,3);query=self.rand(1,2,2)
        feedback=torch.tensor([[[.1,float('nan')],[float('nan'),float('nan')]]],dtype=self.dtype)
        mask=torch.tensor([[[True,False],[False,False]]])
        indices=torch.tensor([[[0,2],[123,123]]]);gates=self.rand(1,2,2)
        out=projector.write(state,query,feedback,mask,indices,gates)
        self.assertTrue(torch.isfinite(out).all())
        with self.assertRaises(ValueError):
            projector.write(state,query,feedback[:,:1],mask[:,:1],indices,gates)
        before=state.clone()
        corrupt_mask=mask.clone();corrupt_mask[0,0,1]=True
        with self.assertRaises(ValueError):
            projector.write(state,query,feedback,corrupt_mask,indices,gates)
        duplicate=indices.clone();duplicate[0,0,1]=duplicate[0,0,0]
        with self.assertRaises(ValueError):
            projector.write(state,query,feedback,mask,duplicate,gates)
        torch.testing.assert_close(state,before)


if __name__=='__main__':
    unittest.main()
