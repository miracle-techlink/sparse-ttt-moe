"""Checks for the optional opaque routed-read inference op."""
import importlib.util
import unittest
import torch
from sparse_ttt.backends.tilelang.token_routed_op import token_routed_read_op


class OpaqueOpTests(unittest.TestCase):
    def test_meta_shape_and_reject_bad_dimensions(self):
        q=torch.empty((2,3,8),device='meta')
        ids=torch.empty((2,3,2),device='meta',dtype=torch.int64)
        g=torch.empty((2,3,2),device='meta',dtype=torch.bfloat16)
        w1=torch.empty((2,4,8,16),device='meta')
        w2=torch.empty((2,4,16,8),device='meta')
        out=token_routed_read_op(q,ids,g,w1,w2)
        self.assertEqual(out.shape,q.shape)
        self.assertEqual(out.dtype,torch.float32)
        with self.assertRaises((ValueError,RuntimeError)):
            token_routed_read_op(q,ids,g,w1,torch.empty((2,4,15,8),device='meta'))

    def test_meta_fullgraph_compilation(self):
        def fn(q, ids, gates, w1, w2):
            return token_routed_read_op(q,ids,gates,w1,w2)
        args=(torch.empty((1,3,8),device='meta'),
              torch.empty((1,3,2),device='meta',dtype=torch.int64),
              torch.empty((1,3,2),device='meta',dtype=torch.bfloat16),
              torch.empty((1,4,8,16),device='meta'),
              torch.empty((1,4,16,8),device='meta'))
        actual=torch.compile(fn,backend='eager',fullgraph=True)(*args)
        self.assertEqual(actual.shape,(1,3,8))
        self.assertEqual(actual.dtype,torch.float32)

    def test_requires_grad_rejected(self):
        q=torch.empty((1,1,8),device='meta',requires_grad=True)
        ids=torch.empty((1,1,1),device='meta',dtype=torch.int64)
        g=torch.empty((1,1,1),device='meta')
        w1=torch.empty((1,2,8,4),device='meta')
        w2=torch.empty((1,2,4,8),device='meta')
        with self.assertRaisesRegex(RuntimeError,'inference-only'):
            token_routed_read_op(q,ids,g,w1,w2)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec('tilelang') is not None, 'requires CUDA and TileLang')
class OpaqueGpuTests(unittest.TestCase):
    def test_compiled_and_eager_match_direct_and_observe_new_state(self):
        from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
        torch.manual_seed(991)
        q=torch.randn(1,51,128,device='cuda',dtype=torch.bfloat16)*.1
        ids=torch.randint(0,32,(1,51,4),device='cuda')
        gates=torch.rand(1,51,4,device='cuda',dtype=torch.bfloat16)
        w1=torch.randn(1,32,128,256,device='cuda')*.02
        w2=torch.randn(1,32,256,128,device='cuda')*.02
        with torch.inference_mode():
            ref=token_routed_read(q,ids,gates,w1,w2,trusted_route=False)
            eager=token_routed_read_op(q,ids,gates,w1,w2)
            compiled=torch.compile(token_routed_read_op, fullgraph=True)
            got=compiled(q,ids,gates,w1,w2)
            torch.testing.assert_close(eager,ref,rtol=0,atol=0)
            torch.testing.assert_close(got,ref,rtol=0,atol=0)
            changed=compiled(q,ids,gates,w1*2,w2*2)
            changed_ref=token_routed_read(q,ids,gates,w1*2,w2*2,trusted_route=False)
            torch.testing.assert_close(changed,changed_ref,rtol=0,atol=0)
            self.assertGreater((got-changed).abs().max().item(),1e-5)


if __name__=='__main__': unittest.main()
