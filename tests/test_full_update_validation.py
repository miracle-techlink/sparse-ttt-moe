"""Contract tests for full-update numerical verification."""
import importlib.util
from pathlib import Path
import unittest
import torch
from sparse_ttt.ops.sparse_ttt.naive import physical_inner_grads
from sparse_ttt.backends.tilelang.physical_update import physical_update_tiled

path = Path(__file__).resolve().parents[1] / 'benchmarks' / 'verify_update.py'
spec = importlib.util.spec_from_file_location('verify_update', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class FullUpdateValidationTests(unittest.TestCase):
    def test_every_meta_vjp_input_against_finite_difference(self):
        vals, target, valid = m.make_case(valid_mode='mixed')
        probes = m.probes_for(m.call_reference(vals,target,valid))
        checks = m.directional_fd(vals,target,valid,probes)
        self.assertEqual(set(checks), set(m.NAMES))
        self.assertTrue(all(x['passed'] for x in checks.values()), checks)

    def test_no_valid_feedback_is_noop_with_finite_vjp(self):
        vals, target, valid = m.make_case(valid_mode='none')
        output = m.call_reference(vals,target,valid)
        torch.testing.assert_close(output[0], vals[1]); torch.testing.assert_close(output[1], vals[2])
        self.assertTrue(torch.isfinite(output[2]).all())
        torch.testing.assert_close(output[3], torch.zeros_like(output[3]))
        out, grads = m.calc(m.call_reference, vals,target,valid,m.probes_for(output))
        self.assertTrue(all(torch.isfinite(x).all() for x in grads))

    def test_feedback_target_is_stop_gradient(self):
        vals,target,valid=m.make_case(valid_mode='all')
        target.requires_grad_(True)
        q,w1,w2,gates,head,bias,lr=vals
        out=physical_update_tiled(q,w1,w2,gates,head,bias,target,valid,lr,backend='emulated')
        objective=sum(x.square().sum() for x in out)
        (target_grad,)=torch.autograd.grad(objective,(target,),allow_unused=True)
        self.assertIsNone(target_grad)

    def test_shared_residual_couples_selected_experts(self):
        vals, target, valid = m.make_case(valid_mode='all')
        q,w1,w2,gates,head,bias,lr = vals
        _,_,g1,_ = physical_inner_grads(q,w1,w2,gates,head,bias,target,valid)
        cross = torch.autograd.grad(g1[:,1].sum(), w2)[0][:,0]
        self.assertGreater(cross.abs().max().item(), 1e-12)

    def test_emulated_update_and_all_vjps_match_same_rounding_eager(self):
        for mode in ('mixed', 'all', 'none'):
            for dtype, compute in ((torch.float64,None), (torch.float32,torch.bfloat16)):
                vals,target,valid=m.make_case(dtype=dtype,valid_mode=mode)
                def op(backend):
                    def run(v,t,mask):
                        q,w1,w2,gates,head,bias,lr=v
                        return physical_update_tiled(q,w1,w2,gates,head,bias,t,mask,lr,
                                                     backend=backend,compute_dtype=compute)
                    return run
                p=m.probes_for(op('eager')(vals,target,valid))
                gold,gg=m.calc(op('eager'),vals,target,valid,p)
                got,cg=m.calc(op('emulated'),vals,target,valid,p)
                for a,b in zip((*gold,*gg),(*got,*cg)):
                    torch.testing.assert_close(a,b,rtol=0,atol=0)


if __name__ == '__main__':
    unittest.main()
