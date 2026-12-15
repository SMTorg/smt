"""Unit tests for SquarExp, RatQuad, and SpectralMixture kernels (PR #1)."""

import unittest

import numpy as np

from smt.kernels import RatQuad, SpectralMixture, SquarExp
from smt.surrogate_models import KRG
from smt.utils.sm_test_case import SMTestCase


class TestSpectralAndRatQuadKernels(SMTestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.X1 = np.linspace(0.0, 4.0, 12).reshape(-1, 1)
        self.X2 = rng.uniform(0.0, 3.0, size=(12, 2))
        self.D1 = np.abs(self.X1[:, None, :] - self.X1[None, :, :]).reshape(-1, 1)
        self.D2 = np.abs(self.X2[:, None, :] - self.X2[None, :, :]).reshape(-1, 2)

    def _assert_psd_and_unit_diag(self, kernel, D, n):
        R = kernel(D).reshape(n, n)
        np.testing.assert_allclose(np.diag(R), 1.0, atol=1e-12)
        self.assertGreaterEqual(float(R.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(R.max()), 1.0 + 1e-12)
        eigs = np.linalg.eigvalsh(0.5 * (R + R.T))
        self.assertGreater(float(eigs.min()), -1e-10)
        return R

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

    def test_psd_bounds_and_negative_spectral_correlations(self):
        self._assert_psd_and_unit_diag(SquarExp([0.6]), self.D1, 12)
        self._assert_psd_and_unit_diag(SquarExp([0.5, 1.3]), self.D2, 12)

        self._assert_psd_and_unit_diag(RatQuad([1.2, 0.8]), self.D1, 12)
        self._assert_psd_and_unit_diag(RatQuad([0.9, 1.8, 0.7, 1.4]), self.D2, 12)

        sm1 = SpectralMixture(
            [0.6, 0.4, 0.05, 0.08, 0.7, 1.6], n_components=2, n_dims=1
        )
        R1 = self._assert_psd_and_unit_diag(sm1, self.D1, 12)
        self.assertLess(float(R1.min()), 0.0)

        sm2 = SpectralMixture(
            [0.5, 0.5, 0.04, 0.07, 0.06, 0.09, 0.8, 0.3, 1.1, 0.9],
            n_components=2,
            n_dims=2,
        )
        R2 = self._assert_psd_and_unit_diag(sm2, self.D2, 12)
        self.assertLess(float(R2.min()), 0.0)

    def test_analytic_grad_and_hessian_1d_and_2d(self):
        D1_nz = self.D1[self.D1[:, 0] > 0]
        D2_nz = self.D2[np.all(self.D2 > 0, axis=1)]

        self._assert_grad_and_hess(SquarExp([0.7]), D1_nz)
        self._assert_grad_and_hess(SquarExp([0.4, 1.1]), D2_nz)

        self._assert_grad_and_hess(RatQuad([1.3, 0.9]), D1_nz)
        self._assert_grad_and_hess(RatQuad([1.1, 2.2, 0.8, 1.5]), D2_nz)

        self._assert_grad_and_hess(
            SpectralMixture([0.7, 0.3, 0.06, 0.11, 0.5, 1.2], n_components=2, n_dims=1),
            D1_nz,
        )
        self._assert_grad_and_hess(
            SpectralMixture(
                [0.6, 0.4, 0.05, 0.08, 0.04, 0.09, 0.6, 0.35, 1.0, 0.7],
                n_components=2,
                n_dims=2,
            ),
            D2_nz,
        )

    def test_krg_training_and_predict_derivatives(self):
        rng = np.random.default_rng(11)
        xt = np.linspace(-3.0, 3.0, 15).reshape(-1, 1)
        yt = np.sinc(xt).ravel()
        xq = np.array([[-1.7], [0.4], [2.1]])

        kernel_factories = [
            lambda: SquarExp([0.5]),
            lambda: RatQuad([1.0, 1.0]),
            lambda: SpectralMixture.from_periodogram(xt, yt, n_components=2),
        ]
        for make_kern in kernel_factories:
            for opt in ("Cobyla", "TNC"):
                sm = KRG(
                    corr=make_kern(),
                    poly="constant",
                    hyper_opt=opt,
                    n_start=2,
                    nugget=1e-6,
                    print_global=False,
                )
                sm.set_training_values(xt, yt)
                sm.train()
                yp = sm.predict_values(xq)
                self.assertEqual(yp.shape, (3, 1))
                self.assertTrue(np.all(np.isfinite(yp)))

                # Verify spatial derivatives via central finite differences
                eps = 1e-6
                dy_ana = sm.predict_derivatives(xq, 0)
                dy_fd = (sm.predict_values(xq + eps) - sm.predict_values(xq - eps)) / (
                    2.0 * eps
                )
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-5, atol=1e-5)

        # 2D predict_derivatives check for SquarExp, RatQuad and SpectralMixture
        X2 = rng.uniform(0.0, 2.0, size=(20, 2))
        y2 = np.sin(2.0 * X2[:, 0]) * np.cos(1.5 * X2[:, 1])
        xq2 = np.array([[0.5, 1.1], [1.4, 0.6]])
        for make_kern in (
            lambda: SquarExp([0.5, 0.5]),
            lambda: RatQuad([1.0, 1.0, 1.0, 1.0]),
            lambda: SpectralMixture.from_periodogram(X2, y2, n_components=2),
        ):
            sm2 = KRG(
                corr=make_kern(),
                poly="constant",
                hyper_opt="Cobyla",
                n_start=1,
                nugget=1e-6,
                print_global=False,
            )
            sm2.set_training_values(X2, y2)
            sm2.train()
            eps = 1e-6
            for kx in range(2):
                dx_step = np.zeros_like(xq2)
                dx_step[:, kx] = eps
                dy_ana = sm2.predict_derivatives(xq2, kx)
                dy_fd = (
                    sm2.predict_values(xq2 + dx_step)
                    - sm2.predict_values(xq2 - dx_step)
                ) / (2.0 * eps)
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-5, atol=1e-5)

    def test_from_periodogram_and_validation_errors(self):
        t = np.linspace(0.0, 10.0, 60).reshape(-1, 1)
        y = np.sin(2.0 * np.pi * t).ravel()
        sm_k = SpectralMixture.from_periodogram(t, y, n_components=2)
        self.assertEqual(sm_k.n_components, 2)
        self.assertEqual(sm_k.theta.size, 6)

        with self.assertRaises(ValueError):
            SpectralMixture([1.0, 2.0], n_dims=1)
        with self.assertRaises(ValueError):
            RatQuad([1.0, 2.0, 3.0])(self.D1)
        with self.assertRaises(ValueError):
            SquarExp([1.0, 2.0])(self.D1)


if __name__ == "__main__":
    unittest.main()
