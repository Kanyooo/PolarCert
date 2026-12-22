import math
from fractions import Fraction as F
import unittest
import numpy as np
import polarcert as pc


class SpectralTests(unittest.TestCase):
    def test_exact_quintic(self):
        a = pc.propagation(['1/3', 1])
        self.assertEqual(a['K2'], [[F(1,3),F(3,8),F(1,4)],[F(1,3),F(2,3),1]])
        self.assertEqual(a['signed'][0], [F(-1),F(-3,4),F(-1,2)])
        # epsilon=(1,sqrt(3/8)) absorbed into the second squared-gain row.
        sol = pc.joint_error([a['K2'][0],[v*F(3,8) for v in a['K2'][1]]], [1,1])
        self.assertLessEqual(sol.lower**2, F(5,4))
        self.assertGreaterEqual(sol.upper**2, F(5,4))
        self.assertTrue(sol.converged)
        self.assertEqual(sum(sol.weights),1)
        self.assertLess(float(sol.upper),math.sqrt(1.5))

    def test_numpy_inputs(self):
        for typ in (np.int64, np.float32, np.float64):
            spec = np.asarray([1,2,3],dtype=typ)
            self.assertEqual(pc.propagation(spec), pc.propagation([1,2,3]))
            self.assertEqual(pc.joint_error(np.array([[4]],dtype=typ),spec[:1]).upper,2)

    def test_no_source(self):
        self.assertEqual(pc.joint_error([[0,0],[1,3]], [1,0]).upper,0)

    def test_positive_budgets_disjoint_maxima(self):
        z = pc.joint_error([[1,0,0],[0,1,0],[0,0,1]],[1,2,3])
        self.assertTrue(z.converged)
        self.assertLessEqual(z.lower**2,14)
        self.assertGreaterEqual(z.upper**2,14)

    def test_iteration_cap(self):
        z = pc.joint_error(np.eye(4),[1]*4,max_iter=1)
        self.assertFalse(z.converged)
        self.assertLessEqual(z.lower,2)
        self.assertGreaterEqual(z.upper,2)

    def test_custom_circuit_and_repeated_spectrum(self):
        a = pc.propagation(['1/2','1/2',1], [(1,0,0,1,0,0),(2,1,0,1,2,0)])
        self.assertEqual(a['multiplicities'],(2,1))
        self.assertEqual(a['signed'][0][0], F(5,2))
        self.assertEqual(a['signed'][0][-1],6)

    def test_finite(self):
        args = (['1/16','15/16'],'1000000')
        steps = pc.block('PS3-64')
        z = pc.certify_spectrum(*args,steps=steps)
        self.assertTrue(z.certified)
        self.assertAlmostEqual(float(z.absolute_upper),.00840835144445,10)
        other = pc.certify_spectrum(*args,steps=steps,method='separate')
        self.assertLessEqual(z.absolute_upper,other.absolute_upper)

    def test_overflow(self):
        z = pc.certify_spectrum([70000],'00')
        self.assertFalse(z.certified)
        self.assertEqual(z.overflow_unresolved_at,1)
        self.assertIsNone(z.normalized_upper)

    def test_bad_data(self):
        for call in [lambda: pc.propagation([-1]),lambda: pc.joint_error([[1]],[-1]),
                     lambda: pc.certify_spectrum([1],'000'),lambda: pc.certify_interval('0'),
                     lambda: pc.select_precision(max_rows=1),
                     lambda: pc.select_precision(singular_interval=(.8,.7)),
                     lambda: pc.select_precision(formats=['FP8','FP32'])]:
            with self.assertRaises(ValueError):
                call()

    def test_witness_library(self):
        w=pc.witnesses()
        self.assertEqual(len(w),20)
        self.assertEqual(w[6][-2],(6,8,9,10))
        self.assertTrue(all(v[-1]>F(1,100) for v in w))

    def test_more_than_one_scheme(self):
        z=pc.certify_interval('111110110000',max_rows=2048,grid=(512,16384,4))
        self.assertTrue(z.certified)
        self.assertEqual(len(z.by_scheme),4)
        self.assertAlmostEqual(z.upper,0.00889301272866,10)

    def test_interval_certified_optimum(self):
        z=pc.select_precision()
        self.assertEqual((z.status,z.k_lower,z.k_upper,z.mask,z.excluded),
                         ('OPTIMAL',7,7,'111110110000',4036))
        self.assertAlmostEqual(z.upper,.00917751140553,10)

    def test_interval_incomplete(self):
        z=pc.select_precision(max_rows=16384)
        self.assertEqual((z.status,z.k_lower,z.k_upper,z.excluded),('BOUNDED',7,8,4064))
        self.assertEqual(z.mask,'111111110000')

    def test_wide(self):
        z=pc.select_precision(singular_interval=(0,1),max_rows=16384)
        self.assertEqual((z.status,z.k_lower,z.k_upper,z.mask),('OPTIMAL',11,11,'111111111101'))

    def test_unresolved_and_subset(self):
        z=pc.select_precision(schemes=['PS2-64'],max_rows=16,tolerance=1e-18,max_refinements=1)
        self.assertEqual(z.status,'UNRESOLVED')
        self.assertEqual(z.k_lower,0)
        self.assertIsNone(z.k_upper)
