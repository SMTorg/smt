"""Unit tests for kernel composition fixes, NormalizedKernel, WeightedSum, DimKernel, and ANOVAKernel (PR #2)."""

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
from smt.surrogate_models import KRG
from smt.utils.sm_test_case import SMTestCase


class _CosKernel(Kernel):
    """Minimal PSD negative-valued cosine correlation kernel for [-1, 1] unit tests."""

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(d)
        f = float(self.theta[0])
        if grad_ind is not None:
            if hess_ind is not None:
                return -((2.0 * np.pi * d[:, :1]) ** 2) * np.cos(2.0 * np.pi * f * d[:, :1])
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

    def test_operator_bugfixes_equality_nbaddition_and_2d_theta(self):
        # Kernel.__eq__ fix
        self.assertEqual(Matern32([0.5]), Matern32([0.5]))
        self.assertNotEqual(Matern32([0.5]), Matern32([0.7]))

        # Sum.__init__ nbaddition fix for Sum(Operator, Operator)
        k_sum_ops = (Matern32([0.5]) * Matern52([0.7])) + (
            SquarSinExp([0.6, 1.2]) * Matern32([0.4])
        )
        self.assertEqual(k_sum_ops.nbaddition, 1)

        # Operator.theta.setter handles 2D (1, p) arrays cleanly
        th_2d = np.array([[0.3, 0.8, 0.5, 1.1, 0.9]])
        k_sum_ops.theta = th_2d
        np.testing.assert_allclose(k_sum_ops.theta, th_2d.ravel(), atol=1e-12)

    def test_sum_product_and_normalized_analytic_derivatives(self):
        D1_nz = self.D1[self.D1[:, 0] > 0]

        # Sum gradient & Hessian (previously added corr2(d) to d/d(theta1))
        k_sum = Matern32([0.7]) + Matern52([1.3])
        self._assert_grad_and_hess(k_sum, D1_nz)

        # Product gradient & Hessian
        k_prod = Matern32([0.6]) * SquarSinExp([0.8, 1.1])
        self._assert_grad_and_hess(k_prod, D1_nz)

        # NormalizedKernel on arbitrary weighted/nested expressions:
        #   (k1 + k2) * (k3 + k4)  and  Constant(w1)*k1*k2 + Constant(w2)*k1 + Constant(w3)*k3
        k_nested = NormalizedKernel(
            (Matern32([0.5]) + Matern52([1.1])) * (Matern32([0.8]) + SquarSinExp([0.7, 1.0]))
        )
        R_n = k_nested(self.D1).reshape(10, 10)
        np.testing.assert_allclose(np.diag(R_n), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(R_n.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(R_n.max()), 1.0 + 1e-12)
        self._assert_grad_and_hess(k_nested, D1_nz)

        k_const_mix = NormalizedKernel(
            Constant([2.0]) * Matern32([0.6]) + Constant([3.0]) * Matern52([1.2])
        )
        R_c = k_const_mix(self.D1).reshape(10, 10)
        np.testing.assert_allclose(np.diag(R_c), 1.0, atol=1e-12)
        self._assert_grad_and_hess(k_const_mix, D1_nz)

    def test_weighted_sum_identifiability_bounds_and_derivatives(self):
        D1_nz = self.D1[self.D1[:, 0] > 0]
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
        np.testing.assert_allclose(sum(ws.branch_values(self.D1)), ws(self.D1), atol=1e-12)

        # Exact analytic gradient & Hessian wrt free weights and inner parameters
        self._assert_grad_and_hess(ws, D1_nz)

    def test_dim_kernel_and_anova_correlation_bounds_and_derivatives(self):
        D3_nz = self.D3[np.all(self.D3 > 0, axis=1)]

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
        self._assert_grad_and_hess(k_mix, D3_nz)

        # ANOVAKernel helper: 3D order-2 -> 3 main + 3 pairwise = 6 branches
        k_anova = ANOVAKernel(n_dims=3, max_order=2)
        self.assertEqual(len(k_anova.branches), 6)
        # 5 free weights + 3*1 (main) + 3*2 (pairwise) = 14 params
        self.assertEqual(k_anova.theta.size, 14)
        R_a = k_anova(self.D3).reshape(16, 16)
        np.testing.assert_allclose(np.diag(R_a), 1.0, atol=1e-12)
        self.assertGreater(float(np.linalg.eigvalsh(0.5 * (R_a + R_a.T)).min()), -1e-10)

    def test_krg_composed_training_predict_derivatives_and_3d_ishigami_anova(self):
        # 1. KRG with arbitrary Operator expressions + TNC & predict_derivatives
        xt = np.linspace(0.0, 4.0, 14).reshape(-1, 1)
        yt = np.sin(1.5 * xt).ravel() + 0.2 * xt.ravel()
        xq = np.array([[0.7], [2.1], [3.3]])

        composed_factories = [
            lambda: (Matern32([0.5]) + Matern52([1.0]))
            * (Matern32([0.7]) + SquarSinExp([0.6, 1.0])),
            lambda: WeightedSum([Matern32([0.5]), SquarSinExp([0.6, 1.0]) * Matern52([0.5])]),
        ]
        for make_kern in composed_factories:
            for opt in ("Cobyla", "TNC"):
                sm = KRG(
                    corr=make_kern(),
                    poly="linear",
                    hyper_opt=opt,
                    n_start=1,
                    nugget=1e-6,
                    print_global=False,
                )
                sm.set_training_values(xt, yt)
                sm.train()
                # Verify unit diagonal on normalized correlation kernel
                self.assertAlmostEqual(
                    float(sm.corr(np.zeros((1, 1)))[0, 0]), 1.0, places=12
                )
                eps = 1e-6
                dy_ana = sm.predict_derivatives(xq, 0)
                dy_fd = (sm.predict_values(xq + eps) - sm.predict_values(xq - eps)) / (
                    2.0 * eps
                )
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

        # 2. 3D Ishigami ANOVA training & spatial derivatives in native SMT KRG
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
            nugget=1e-6,
            print_global=False,
        )
        sm_a.set_training_values(X_tr, y_tr)
        sm_a.train()
        y_pred = sm_a.predict_values(X_te).ravel()
        rmse_anova = float(np.sqrt(np.mean((y_pred - y_te) ** 2)))

        sm_prod = KRG(
            corr="matern52",
            poly="constant",
            hyper_opt="Cobyla",
            n_start=2,
            nugget=1e-6,
            print_global=False,
        )
        sm_prod.set_training_values(X_tr, y_tr)
        sm_prod.train()
        rmse_prod = float(np.sqrt(np.mean((sm_prod.predict_values(X_te).ravel() - y_te) ** 2)))
        self.assertLess(rmse_anova, 0.5 * rmse_prod)

        # Verify 3D predict_derivatives against central finite differences
        xq3 = X_te[:3]
        eps = 1e-6
        for kx in range(3):
            step = np.zeros_like(xq3)
            step[:, kx] = eps
            dy_ana = sm_a.predict_derivatives(xq3, kx)
            dy_fd = (sm_a.predict_values(xq3 + step) - sm_a.predict_values(xq3 - step)) / (
                2.0 * eps
            )
            np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

        # Validation error checks
        with self.assertRaises(ValueError):
            WeightedSum([])
        with self.assertRaises(ValueError):
            ANOVAKernel(n_dims=2, max_order=3)
        with self.assertRaises(ValueError):
            DimKernel(PowExp([0.5]), dims=())


if __name__ == "__main__":
    unittest.main()
