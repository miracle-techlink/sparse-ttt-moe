"""Two-event whole-layer checks for routed/selected-state native candidates."""
import unittest
import torch
from sparse_ttt.layers import SparseTTTLayer


class NativeLayerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_event_full_meta_gradients_match(self):
        for compute_dtype in (None, torch.bfloat16):
            with self.subTest(compute_dtype=compute_dtype):
                torch.manual_seed(913)
                gold=SparseTTTLayer(width=4,hidden=5,experts=3,topk=2,sensor_dim=2,
                                    backend='eager_native',compute_dtype=compute_dtype).double()
                actual=SparseTTTLayer(width=4,hidden=5,experts=3,topk=2,sensor_dim=2,
                                      backend='emulated_native',compute_dtype=compute_dtype).double()
                actual.load_state_dict(gold.state_dict())
                contexts=[torch.randn(2,4,dtype=torch.float64) for _ in range(2)]
                actions=[torch.randn(2,4,dtype=torch.float64) for _ in range(2)]
                outcomes=[torch.randn(2,2,dtype=torch.float64) for _ in range(2)]
                noise=torch.randn(2,4,dtype=torch.float64)
                active=torch.ones(2,dtype=torch.bool)

                def run(model):
                    state=model.initial_state(2)
                    measurements=[]
                    for event in range(2):
                        pending=model.begin_transition(contexts[event],actions[event],state,active)
                        measurements.extend((pending.indices,pending.gates))
                        state,pred,loss=model.commit(state,pending,outcomes[event],exact_meta=True)
                        measurements.extend((pred,loss))
                    result=model.action_flow(contexts[-1],noise,state,steps=2)
                    grads=torch.autograd.grad(result.square().sum(),tuple(model.parameters()),allow_unused=False)
                    return (*measurements,state.w1,state.w2,result,*grads)

                for left,right in zip(run(gold),run(actual)):
                    torch.testing.assert_close(left,right,rtol=1e-7,atol=1e-9)

    def test_invalid_feedback_only_updates_other_session(self):
        torch.manual_seed(914)
        model=SparseTTTLayer(width=4,hidden=5,experts=3,topk=2,sensor_dim=2,
                             backend='emulated_native').double()
        state=model.initial_state(2)
        context=torch.randn(2,4,dtype=torch.float64)
        action=torch.randn(2,4,dtype=torch.float64)
        pending=model.begin_transition(context,action,state,torch.ones(2,dtype=torch.bool))
        target=torch.randn(2,2,dtype=torch.float64)
        target[1]=float('nan')
        new,pred,loss=model.commit(state,pending,target,feedback_valid=torch.tensor([True,False]),exact_meta=True)
        self.assertTrue(torch.equal(new.w1[1],state.w1[1]))
        self.assertTrue(torch.equal(new.w2[1],state.w2[1]))
        self.assertEqual(loss[1].item(),0.)
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(torch.equal(new.version,torch.tensor([1,0])))


if __name__ == '__main__':
    unittest.main()
