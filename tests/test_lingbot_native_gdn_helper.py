"""CPU checks for explicit native-GDN feedback routing and staging."""
import unittest
import torch
from benchmarks.lingbot_native_gdn_helper import NativeGDNWriter, align_action_feedback


class NativeWriterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(394)
        self.layers=(0,4);self.d=2;self.h=3;self.e=3;self.p=2

    def writer(self):
        return NativeGDNWriter(self.layers,d=self.d,h=self.h,experts=self.e,
                               feedback_dim=self.p,device='cpu',seed=43,dtype=torch.float64)

    def sample(self):
        state={i:(torch.randn(1,self.e,self.h,self.h,dtype=torch.float64,requires_grad=True),)
               for i in self.layers}
        ids=torch.tensor([[[0,1],[1,2],[0,2]]])
        events={i:(torch.randn(1,3,self.d,dtype=torch.float64,requires_grad=True),
                   ids,torch.rand(1,3,2,dtype=torch.float64,requires_grad=True)) for i in self.layers}
        feedback=torch.randn(1,2,self.p,dtype=torch.float64,requires_grad=True)
        mask=torch.tensor([[[True,False],[True,True]]])
        return state,events,feedback,mask

    def test_alignment_requires_explicit_correct_offsets(self):
        f=torch.tensor([[[2.],[3.]]]);mask=torch.ones_like(f,dtype=torch.bool)
        a,m,v=align_action_feedback(f,mask,query_tokens=4,action_offset=1)
        torch.testing.assert_close(a,torch.tensor([[[0.],[2.],[3.],[0.]]]))
        self.assertEqual(v.tolist(),[[False,True,True,False]])
        self.assertEqual(m[:,:,0].tolist(),[[False,True,True,False]])
        with self.assertRaises(ValueError):
            align_action_feedback(f,mask,query_tokens=2,action_offset=1)

    def test_layer_projectors_are_reproducible_and_rng_isolated(self):
        torch.manual_seed(123);ref=torch.rand(3)
        torch.manual_seed(123);a=self.writer();observed=torch.rand(3)
        torch.testing.assert_close(ref,observed)
        b=self.writer()
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y)
        self.assertFalse(torch.equal(a.projectors['0'].key.weight,a.projectors['4'].key.weight))
        self.assertGreater(a.parameter_count,0)

    def test_native_event_is_staged_functional_and_differentiable(self):
        w=self.writer();state,events,feedback,mask=self.sample()
        previous={i:s[0].detach().clone() for i,s in state.items()}
        updated,ms=w.timed_write(state,events,feedback,mask,event_id=0,action_offset=1)
        self.assertGreaterEqual(ms,0.)
        for i in self.layers:
            torch.testing.assert_close(state[i][0],previous[i])
            self.assertGreater((updated[i][0]-previous[i]).norm().item(),0.)
        loss=sum(updated[i][0].square().sum() for i in self.layers)
        gs,gq,gy=torch.autograd.grad(loss,(state[0][0],events[0][0],feedback),allow_unused=True)
        self.assertTrue(torch.isfinite(gs).all() and torch.isfinite(gq).all())
        self.assertIsNone(gy)
        with self.assertRaises(ValueError):
            w.write(state,events,feedback,mask,event_id=0,action_offset=1)

    def test_invalid_later_layer_does_not_consume_event_or_mutate_state(self):
        w=self.writer();state,events,feedback,mask=self.sample()
        previous={i:s[0].detach().clone() for i,s in state.items()}
        badq=events[4][0].detach().clone();badq[0,1,0]=float('nan')
        events[4]=(badq,events[4][1],events[4][2])
        with self.assertRaises(ValueError):
            w.write(state,events,feedback,mask,event_id=1,action_offset=1)
        self.assertEqual(w.last_event,-1)
        for i in self.layers:torch.testing.assert_close(state[i][0],previous[i])

    def test_compaction_matches_full_token_recurrence_and_rejects_empty(self):
        w=self.writer();state,events,feedback,mask=self.sample()
        mask[:,0]=False  # only the second real action has observed feedback
        q,idx,g=events[0]
        aligned,fullmask,valid=align_action_feedback(feedback,mask,query_tokens=q.shape[1],action_offset=1)
        expected=w.projectors['0'].write(state[0][0],q,aligned,fullmask,idx,g,valid)
        updated=w.write(state,events,feedback,mask,event_id=0,action_offset=1)
        torch.testing.assert_close(updated[0][0],expected)
        with self.assertRaises(ValueError):
            w.write(state,events,feedback,torch.zeros_like(mask),event_id=1,action_offset=1)
        self.assertEqual(w.last_event,0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA not available')
    def test_cuda_writer_matches_cpu_and_does_not_reset_cuda_rng(self):
        device=torch.device('cuda:0')
        # Capture device RNG state without drawing sample noise; initialization
        # must not change the model's future CUDA noise stream.
        before=torch.cuda.get_rng_state(device)
        gpu_writer=NativeGDNWriter(self.layers,d=self.d,h=self.h,experts=self.e,
            feedback_dim=self.p,device=device,seed=43,dtype=torch.float64)
        torch.testing.assert_close(torch.cuda.get_rng_state(device),before)
        cpu_writer=self.writer();state,events,feedback,mask=self.sample()
        cpu=cpu_writer.write(state,events,feedback,mask,event_id=0,action_offset=1)
        gpu_state={i:(state[i][0].to(device),) for i in self.layers}
        gpu_events={i:tuple(x.to(device) for x in events[i]) for i in self.layers}
        gpu=gpu_writer.write(gpu_state,gpu_events,feedback.to(device),mask.to(device),
                             event_id=0,action_offset=1)
        for i in self.layers:
            torch.testing.assert_close(gpu[i][0].cpu(),cpu[i][0],rtol=1e-10,atol=1e-10)


if __name__=='__main__': unittest.main()
