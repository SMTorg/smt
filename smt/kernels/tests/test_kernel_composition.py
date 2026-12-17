"""Unit tests for kernel composition fixes, NormalizedKernel, WeightedSum, DimKernel, and ANOVAKernel."""

import copy
import pickle
import unittest

import numpy as np

from smt.kernels import (
    ANOVAKernel,
    Constant,
    DimKernel,
    Kernel,
    Matern32,
    Matern52,
    NormalizedKernel,
    PowExp,
    SquarSinExp,
    WeightedSum,
)
from smt.kernels.kernels import _Constant
from smt.surrogate_models import KRG
from smt.utils.sm_test_case import SMTestCase


class _CosKernel(Kernel):
    """Minimal PSD negative-valued cosine correlation kernel for [-1, 1] unit tests."""

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(d)
        f = float(self.theta[0])
        if grad_ind is not None:
            if hess_ind is not None:
                return -((2.0 * np.pi * d[:, :1]) ** 2) * np.cos(
                    2.0 * np.pi * f * d[:, :1]
                )
            return -2.0 * np.pi * d[:, :1] * np.sin(2.0 * np.pi * f * d[:, :1])
        r = np.cos(2.0 * np.pi * f * d[:, :1])
        if derivative_params is not None:
            dx = np.atleast_2d(derivative_params["dx"])
            return r, -2.0 * np.pi * f * np.sin(2.0 * np.pi * f * dx[:, :1])
        return r


class TestKernelCompositionAndANOVA(SMTestCase):
    def setUp(self):
        rng = np.random.default_rng(13)
        self.X1 = np.linspace(0.0, 3.5, 10).reshape(-1, 1)
        self.X3 = rng.uniform(-np.pi, np.pi, size=(16, 3))
        self.D1 = np.abs(self.X1[:, None, :] - self.X1[None, :, :]).reshape(-1, 1)
        self.D3 = np.abs(self.X3[:, None, :] - self.X3[None, :, :]).reshape(-1, 3)
        # Include exact zero lags and partial-zero lags for derivative checks
        self.D1_with_zero = np.vstack(
            [np.zeros((1, 1)), self.D1[self.D1[:, 0] > 0][:15]]
        )
        self.D3_with_zero = np.vstack(
            [
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [0.0, 0.7, 1.1],
                        [0.9, 0.0, 0.4],
                        [0.5, 1.2, 0.0],
                    ]
                ),
                self.D3[np.all(self.D3 > 0, axis=1)][:15],
            ]
        )

    def _assert_grad_and_hess(self, kernel, D, eps=1e-6, tol=1e-4):
        th0 = kernel.theta.copy()
        n_th = th0.size
        for i in range(n_th):
            kernel.theta = th0.copy()
            g_ana = kernel(D, grad_ind=i)
            tp, tm = th0.copy(), th0.copy()
            tp[i] += eps
            tm[i] -= eps
            kernel.theta = tp
            rp = kernel(D)
            kernel.theta = tm
            rm = kernel(D)
            g_fd = (rp - rm) / (2.0 * eps)
            np.testing.assert_allclose(g_ana, g_fd, rtol=tol, atol=tol)

            for j in range(n_th):
                kernel.theta = th0.copy()
                h_ana = kernel(D, grad_ind=i, hess_ind=j)
                tp, tm = th0.copy(), th0.copy()
                tp[j] += eps
                tm[j] -= eps
                kernel.theta = tp
                gp = kernel(D, grad_ind=i)
                kernel.theta = tm
                gm = kernel(D, grad_ind=i)
                h_fd = (gp - gm) / (2.0 * eps)
                np.testing.assert_allclose(h_ana, h_fd, rtol=tol, atol=tol)
        kernel.theta = th0

    def _assert_spatial_derivs(self, kernel, dx, eps=1e-6, tol=1e-4):
        r, dr_ana = kernel(np.abs(dx), derivative_params={"dx": dx})
        np.testing.assert_allclose(r, kernel(np.abs(dx)), rtol=1e-12, atol=1e-12)
        dr_fd = np.zeros_like(dx, dtype=float)
        for p in range(dx.shape[1]):
            step = np.zeros_like(dx, dtype=float)
            step[:, p] = eps
            rp = kernel(np.abs(dx + step)).ravel()
            rm = kernel(np.abs(dx - step)).ravel()
            dr_fd[:, p] = (rp - rm) / (2.0 * eps)
        np.testing.assert_allclose(dr_ana, dr_fd, rtol=tol, atol=tol)

    def test_operator_bugfixes_equality_nbaddition_and_2d_theta(self):
        # Structural equality on Leaf, _Constant, Operator, NormalizedKernel, WeightedSum, DimKernel
        self.assertEqual(Matern32([0.5]), Matern32([0.5]))
        self.assertNotEqual(Matern32([0.5]), Matern32([0.7]))
        self.assertEqual(_Constant(2.0), _Constant(2.0))
        self.assertNotEqual(_Constant(2.0), _Constant(3.0))
        self.assertNotEqual(
            Matern32([0.5]) + Matern52([0.5]), Matern52([0.5]) + Matern32([0.5])
        )
        self.assertNotEqual(
            NormalizedKernel(Matern32([0.5])), NormalizedKernel(Matern52([0.5]))
        )
        self.assertNotEqual(
            WeightedSum([Matern32([0.5]), Matern52([0.5])]),
            WeightedSum([Matern52([0.5]), Matern32([0.5])]),
        )
        self.assertNotEqual(
            DimKernel(Matern32([0.5]), 0), DimKernel(Matern32([0.5]), 1)
        )
        self.assertNotEqual(
            DimKernel(Matern32([0.5]), 0), DimKernel(Matern52([0.5]), 0)
        )
        self.assertEqual(DimKernel(Matern32([0.5]), 0), DimKernel(Matern32([0.5]), 0))

        # Sum.__init__ nbaddition fix for Sum(Operator, Operator)
        k_sum_ops = (Matern32([0.5]) * Matern52([0.7])) + (
            SquarSinExp([0.6, 1.2]) * Matern32([0.4])
        )
        self.assertEqual(k_sum_ops.nbaddition, 1)

        # Operator.theta.setter handles 2D (1, p) arrays cleanly
        th_2d = np.array([[0.3, 0.8, 0.5, 1.1, 0.9]])
        k_sum_ops.theta = th_2d
        np.testing.assert_allclose(k_sum_ops.theta, th_2d.ravel(), atol=1e-12)

        # Constant and _Constant derivatives
        dx = np.array([[-0.7], [0.0], [1.2]])
        c_free = Constant([2.5])
        self._assert_grad_and_hess(c_free, np.abs(dx))
        self._assert_spatial_derivs(c_free, dx)
        c_fixed = _Constant(0.5)
        np.testing.assert_allclose(c_fixed(np.abs(dx), grad_ind=0), 0.0, atol=1e-15)
        self._assert_spatial_derivs(c_fixed, dx)

    def test_sum_product_and_normalized_analytic_derivatives(self):
        dx1 = np.array([[-1.3], [-0.4], [0.0], [0.6], [1.7]])

        # Sum gradient, Hessian (incl. d = 0), and signed spatial derivatives
        k_sum = Matern32([0.7]) + Matern52([1.3])
        self._assert_grad_and_hess(k_sum, self.D1_with_zero)
        self._assert_spatial_derivs(k_sum, dx1)

        # Product gradient, Hessian (incl. d = 0), and signed spatial derivatives
        k_prod = Matern32([0.6]) * SquarSinExp([0.8, 1.1])
        self._assert_grad_and_hess(k_prod, self.D1_with_zero)
        self._assert_spatial_derivs(k_prod, dx1)

        # NormalizedKernel fast path (constant corr(0)) on nested expression: (k1+k2)*(k3+k4)
        k_nested = NormalizedKernel(
            (Matern32([0.5]) + Matern52([1.1]))
            * (Matern32([0.8]) + SquarSinExp([0.7, 1.0]))
        )
        R_n = k_nested(self.D1).reshape(10, 10)
        np.testing.assert_allclose(np.diag(R_n), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(R_n.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(R_n.max()), 1.0 + 1e-12)
        self._assert_grad_and_hess(k_nested, self.D1_with_zero)
        self._assert_spatial_derivs(k_nested, dx1)

        # NormalizedKernel full quotient rule (theta-dependent corr(0)): Constant*k1 + Constant*k2
        k_const_mix = NormalizedKernel(
            Constant([2.0]) * Matern32([0.6]) + Constant([3.0]) * Matern52([1.2])
        )
        R_c = k_const_mix(self.D1).reshape(10, 10)
        np.testing.assert_allclose(np.diag(R_c), 1.0, atol=1e-12)
        self._assert_grad_and_hess(k_const_mix, self.D1_with_zero)
        self._assert_spatial_derivs(k_const_mix, dx1)

        # Non-positive corr(0) must raise ValueError
        with self.assertRaises(ValueError):
            NormalizedKernel(Constant([0.0]))(self.D1_with_zero)
        with self.assertRaises(ValueError):
            NormalizedKernel(_Constant(-1.0))(self.D1_with_zero)

        # Cache invalidation when updating k.theta OR mutating k.corr.theta directly
        k_cached = NormalizedKernel(
            Constant([1.0]) * Matern32([0.6]) + Constant([3.0]) * Matern52([1.2])
        )
        r_before = k_cached(self.D1_with_zero).copy()
        # Direct inner mutation must invalidate the corr(0) cache
        k_cached.corr.theta = np.array([4.0, 0.6, 1.0, 1.2])
        r_after = k_cached(self.D1_with_zero)
        self.assertAlmostEqual(float(r_after[0, 0]), 1.0, places=12)
        self.assertGreater(float(np.max(np.abs(r_after - r_before))), 1e-3)
        self._assert_grad_and_hess(k_cached, self.D1_with_zero)

    def test_weighted_sum_identifiability_bounds_and_derivatives(self):
        dx1 = np.array([[-1.2], [-0.5], [0.0], [0.4], [1.5]])

        # Single-branch WeightedSum (M = 1 -> zero free weights)
        ws1 = WeightedSum([Matern52([0.9])], weights=[3.0])
        self.assertEqual(ws1.theta.size, 1)
        np.testing.assert_allclose(ws1.normalized_weights, [1.0], atol=1e-12)
        self._assert_grad_and_hess(ws1, self.D1_with_zero)
        self._assert_spatial_derivs(ws1, dx1)

        # 3-branch WeightedSum (tests off-diagonal weight-weight Hessian and negative values)
        ws = WeightedSum(
            [Matern32([0.6]), Matern52([1.1]), _CosKernel([0.75])],
            weights=[2.0, 3.0, 5.0],
        )
        # 3 branches -> 2 identifiable free weights + 1 + 1 + 1 = 5 params
        self.assertEqual(ws.theta.size, 5)
        np.testing.assert_allclose(ws.normalized_weights, [0.2, 0.3, 0.5], atol=1e-12)

        # PSD, unit diagonal, [-1, 1] bounds, and negative values attained
        R = ws(self.D1).reshape(10, 10)
        np.testing.assert_allclose(np.diag(R), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(R.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(R.max()), 1.0 + 1e-12)
        self.assertLess(float(R.min()), 0.0)
        self.assertGreater(float(np.linalg.eigvalsh(0.5 * (R + R.T)).min()), -1e-10)

        # Branch values reconstruct total exactly
        np.testing.assert_allclose(
            sum(ws.branch_values(self.D1)), ws(self.D1), atol=1e-12
        )

        # Exact analytic gradient, Hessian (incl. d = 0), and signed spatial derivatives
        self._assert_grad_and_hess(ws, self.D1_with_zero)
        self._assert_spatial_derivs(ws, dx1)

        # Unwrapped additive / nested operator (and DimKernel(Sum)) branches are auto-normalized
        ws_auto = WeightedSum(
            [
                Matern32([0.6]) + Matern52([1.1]),
                (Matern32([0.5]) + Matern52([0.9]))
                * (Matern32([0.8]) + Matern52([1.2])),
                DimKernel(Matern32([0.7]) + Matern52([1.3]), 0),
            ],
            weights=[1.5, 2.5, 1.0],
        )
        R_auto = ws_auto(self.D1).reshape(10, 10)
        np.testing.assert_allclose(np.diag(R_auto), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(R_auto.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(R_auto.max()), 1.0 + 1e-12)
        self._assert_grad_and_hess(ws_auto, self.D1_with_zero)
        self._assert_spatial_derivs(ws_auto, dx1)

    def test_dim_kernel_and_anova_correlation_bounds_and_derivatives(self):
        dx3 = np.array(
            [
                [-0.8, 0.5, -1.1],
                [0.4, -0.9, 0.6],
                [0.0, 0.7, -0.3],
                [1.1, -0.4, 0.8],
            ]
        )

        # Multi-dimensional DimKernel slice (dims=(0, 2))
        dk_2d = DimKernel(Matern52([0.6, 1.2]), dims=(0, 2))
        self._assert_grad_and_hess(dk_2d, self.D3_with_zero)
        self._assert_spatial_derivs(dk_2d, dx3)
        _, dr_2d = dk_2d(np.abs(dx3), derivative_params={"dx": dx3})
        np.testing.assert_allclose(dr_2d[:, 1], 0.0, atol=1e-15)

        # Arbitrary mixed combination: w1*k1(d1)*k2(d2) + w2*k1(d1) + w3*cos(d3)
        k_mix = WeightedSum(
            [
                DimKernel(Matern32([0.6]), 0) * DimKernel(Matern52([1.1]), 1),
                DimKernel(Matern32([0.4]), 0),
                DimKernel(_CosKernel([0.7]), 2),
            ],
            weights=[2.5, 1.0, 3.5],
        )
        R = k_mix(self.D3).reshape(16, 16)
        np.testing.assert_allclose(np.diag(R), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(R.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(R.max()), 1.0 + 1e-12)
        self.assertLess(float(R.min()), 0.0)
        self.assertGreater(float(np.linalg.eigvalsh(0.5 * (R + R.T)).min()), -1e-10)
        self._assert_grad_and_hess(k_mix, self.D3_with_zero)
        self._assert_spatial_derivs(k_mix, dx3)

        # ANOVAKernel helper: 3D order-2 -> 3 main + 3 pairwise = 6 branches
        k_anova = ANOVAKernel(n_dims=3, max_order=2)
        self.assertEqual(len(k_anova.branches), 6)
        # 5 free weights + 3*1 (main) + 3*2 (pairwise) = 14 params
        self.assertEqual(k_anova.theta.size, 14)
        R_a = k_anova(self.D3).reshape(16, 16)
        np.testing.assert_allclose(np.diag(R_a), 1.0, atol=1e-12)
        self.assertGreater(float(np.linalg.eigvalsh(0.5 * (R_a + R_a.T)).min()), -1e-10)

    def test_deepcopy_and_pickle_roundtrip(self):
        kernels_to_check = [
            (
                NormalizedKernel(
                    (Matern32([0.5]) + Matern52([1.1])) * SquarSinExp([0.7, 1.0])
                ),
                self.D1_with_zero,
            ),
            (
                WeightedSum(
                    [Matern32([0.6]), Matern52([1.1])],
                    weights=[2.0, 5.0],
                ),
                self.D1_with_zero,
            ),
            (ANOVAKernel(n_dims=3, max_order=2), self.D3_with_zero),
        ]
        for kern, D in kernels_to_check:
            ref = kern(D)
            k_copy = copy.deepcopy(kern)
            k_pkl = pickle.loads(pickle.dumps(kern))
            self.assertEqual(kern, k_copy)
            self.assertEqual(kern, k_pkl)
            np.testing.assert_allclose(k_copy(D), ref, atol=1e-15)
            np.testing.assert_allclose(k_pkl(D), ref, atol=1e-15)

    def test_krg_composed_training_predict_derivatives_and_3d_ishigami_anova(self):
        # 1. KRG with arbitrary Operator expressions + TNC & predict_derivatives
        xt = np.linspace(0.0, 4.0, 14).reshape(-1, 1)
        yt = np.sin(1.5 * xt).ravel() + 0.2 * xt.ravel()
        xq = np.array([[0.7], [2.1], [3.3]])

        composed_factories = [
            lambda: (
                (Matern32([0.5]) + Matern52([1.0]))
                * (Matern32([0.7]) + SquarSinExp([0.6, 1.0]))
            ),
            lambda: WeightedSum(
                [Matern32([0.5]), SquarSinExp([0.6, 1.0]) * Matern52([0.5])]
            ),
        ]
        for make_kern in composed_factories:
            for opt in ("Cobyla", "TNC"):
                sm = KRG(
                    corr=make_kern(),
                    poly="linear",
                    hyper_opt=opt,
                    n_start=1,
                    nugget=1e-5,
                    seed=42,
                    print_global=False,
                )
                sm.set_training_values(xt, yt)
                sm.train()
                # Verify unit diagonal on normalized correlation kernel
                self.assertAlmostEqual(
                    float(sm.corr(np.zeros((1, 1)))[0, 0]), 1.0, places=12
                )
                eps = 1e-5
                dy_ana = sm.predict_derivatives(xq, 0)
                dy_fd = (sm.predict_values(xq + eps) - sm.predict_values(xq - eps)) / (
                    2.0 * eps
                )
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

                dv_ana = sm.predict_variance_derivatives(xq, 0)
                dv_fd = (
                    sm.predict_variances(xq + eps) - sm.predict_variances(xq - eps)
                ) / (2.0 * eps)
                np.testing.assert_allclose(dv_ana, dv_fd, rtol=1e-4, atol=1e-4)

        # 2. 3D Ishigami ANOVA training, serialization, & spatial derivatives in native SMT KRG
        rng = np.random.default_rng(0)
        X_tr = rng.uniform(-np.pi, np.pi, size=(60, 3))
        y_tr = (
            np.sin(X_tr[:, 0])
            + 7.0 * (np.sin(X_tr[:, 1]) ** 2)
            + 0.1 * (X_tr[:, 2] ** 4) * np.sin(X_tr[:, 0])
        )
        X_te = rng.uniform(-np.pi, np.pi, size=(120, 3))
        y_te = (
            np.sin(X_te[:, 0])
            + 7.0 * (np.sin(X_te[:, 1]) ** 2)
            + 0.1 * (X_te[:, 2] ** 4) * np.sin(X_te[:, 0])
        )

        k_anova = ANOVAKernel(n_dims=3, max_order=2)
        sm_a = KRG(
            corr=k_anova,
            poly="constant",
            hyper_opt="Cobyla",
            n_start=2,
            nugget=1e-5,
            seed=42,
            print_global=False,
        )
        sm_a.set_training_values(X_tr, y_tr)
        sm_a.train()
        y_pred = sm_a.predict_values(X_te).ravel()
        rmse_anova = float(np.sqrt(np.mean((y_pred - y_te) ** 2)))

        # Trained KRG pickle round-trip
        sm_a_pkl = pickle.loads(pickle.dumps(sm_a))
        np.testing.assert_allclose(
            sm_a_pkl.predict_values(X_te[:5]),
            sm_a.predict_values(X_te[:5]),
            atol=1e-12,
        )

        sm_prod = KRG(
            corr="matern52",
            poly="constant",
            hyper_opt="Cobyla",
            n_start=2,
            nugget=1e-5,
            seed=42,
            print_global=False,
        )
        sm_prod.set_training_values(X_tr, y_tr)
        sm_prod.train()
        rmse_prod = float(
            np.sqrt(np.mean((sm_prod.predict_values(X_te).ravel() - y_te) ** 2))
        )
        self.assertLess(rmse_anova, 0.5 * rmse_prod)

        # Verify 3D predict_derivatives against central finite differences
        xq3 = X_te[:3]
        eps = 1e-5
        for kx in range(3):
            step = np.zeros_like(xq3)
            step[:, kx] = eps
            dy_ana = sm_a.predict_derivatives(xq3, kx)
            dy_fd = (
                sm_a.predict_values(xq3 + step) - sm_a.predict_values(xq3 - step)
            ) / (2.0 * eps)
            np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

        # Validation error checks
        with self.assertRaises(ValueError):
            WeightedSum([])
        with self.assertRaises(ValueError):
            WeightedSum([Matern32([0.5]), Matern52([0.5])], weights=[1.0, -0.5])
        with self.assertRaises(ValueError):
            WeightedSum([Matern32([0.5]), Matern52([0.5])]).theta = np.array([1.0])
        with self.assertRaises(ValueError):
            ANOVAKernel(n_dims=2, max_order=3)
        with self.assertRaises(ValueError):
            DimKernel(PowExp([0.5]), dims=())
        with self.assertRaises(ValueError):
            DimKernel(Matern32([0.5]), dims=-1)
        with self.assertRaises(ValueError):
            DimKernel(Matern32([0.5]), dims=(0, 0))
        with self.assertRaises(IndexError):
            DimKernel(Matern32([0.5]), dims=2)(np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
