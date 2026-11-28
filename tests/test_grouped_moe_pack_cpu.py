"""CPU-only validation of fixed-shape grouped MoE route metadata."""
import unittest
import torch
from benchmarks.grouped_moe_a100_candidate import pack_routes


class RoutePackingTests(unittest.TestCase):
    def test_stable_offsets_and_reconstruction(self):
        ids=torch.tensor([[2,0],[1,0],[2,3]],dtype=torch.int64)
        order,rows,offs=pack_routes(ids,5)
        self.assertEqual(order.tolist(),[1,3,2,0,4,5])
        self.assertEqual(rows.tolist(),[0,1,1,0,2,2])
        self.assertEqual(offs.tolist(),[2,3,5,6,6])
        self.assertEqual(offs.dtype,torch.int32)
        self.assertEqual(ids.flatten()[order].tolist(),[0,0,1,2,2,3])

    def test_gate_gradient_survives_permutation(self):
        ids=torch.tensor([[2,0],[1,0],[2,3]],dtype=torch.int32)
        gates=torch.randn(3,2,dtype=torch.float64,requires_grad=True)
        order,_,_=pack_routes(ids,5)
        coeff=torch.arange(1,7,dtype=torch.float64)
        packed=gates.flatten().index_select(0,order)
        grad,=torch.autograd.grad((packed*coeff).sum(),gates)
        expected=torch.zeros(6,dtype=torch.float64).scatter(0,order,coeff).reshape_as(gates)
        torch.testing.assert_close(grad,expected)

    def test_bad_shapes_rejected(self):
        with self.assertRaises(ValueError): pack_routes(torch.ones(2,3,4,dtype=torch.long),4)
        with self.assertRaises(ValueError): pack_routes(torch.ones(2,3),4)
        with self.assertRaises(ValueError): pack_routes(torch.ones(0,3,dtype=torch.long),4)


if __name__=='__main__':
    unittest.main()
