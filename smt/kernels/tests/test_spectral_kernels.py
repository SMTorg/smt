"""Unit tests for SquarExp, RatQuad, and SpectralMixture correlation kernels."""

import copy
import pickle
import unittest

import numpy as np

from smt.kernels import (
    BochnerKernel,
    Cosine,
    Matern32,
    RatQuad,
    Sinc,
    SpectralMixture,
    SquarExp,
    SquarSinExp,
    WeightedSum,
    Wendland,
)
from smt.surrogate_models import KRG
from smt.surrogate_models.krg_based.krg_sampling import eig_grid, sample_eigen
from smt.utils.quadrature import gauss_legendre_grid
from smt.utils.sm_test_case import SMTestCase


class TestSpectralAndRatQuadKernels(SMTestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.X1 = np.linspace(0.0, 4.0, 12).reshape(-1, 1)
        self.X2 = rng.uniform(0.0, 3.0, size=(12, 2))
        self.D1 = np.abs(self.X1[:, None, :] - self.X1[None, :, :]).reshape(-1, 1)
        self.D2 = np.abs(self.X2[:, None, :] - self.X2[None, :, :]).reshape(-1, 2)
        # Include exact diagonal d = 0 AND partial-zero lags [0, d2] / [d1, 0]
        self.D1_with_zero = np.vstack([np.zeros((1, 1)), self.D1[:15]])
        self.D2_with_zero = np.vstack(
            [
                np.array([[0.0, 0.0], [0.0, 0.7], [1.1, 0.0]]),
                self.D2[:15],
            ]
        )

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

    def _assert_spatial_derivatives(self, kernel, dx, eps=1e-6, tol=1e-5):
        d = np.abs(dx)
        r_ana, dr_ana = kernel(d, derivative_params={"dx": dx})
        np.testing.assert_allclose(r_ana, kernel(d), atol=1e-12)
        for p in range(dx.shape[1]):
            step = np.zeros_like(dx)
            step[:, p] = eps
            rp = kernel(np.abs(dx + step))
            rm = kernel(np.abs(dx - step))
            dr_fd = (rp - rm) / (2.0 * eps)
            np.testing.assert_allclose(dr_ana[:, p : p + 1], dr_fd, rtol=tol, atol=tol)

    def test_psd_bounds_and_negative_spectral_correlations(self):
        self._assert_psd_and_unit_diag(SquarExp([0.6]), self.D1, 12)
        self._assert_psd_and_unit_diag(SquarExp([0.5, 1.3]), self.D2, 12)

        self._assert_psd_and_unit_diag(RatQuad([1.2, 0.8]), self.D1, 12)
        self._assert_psd_and_unit_diag(RatQuad([0.9, 1.8, 0.7, 1.4]), self.D2, 12)

        # Q=1 (no weight parameter): theta = [v, mu]
        sm1_q1 = SpectralMixture([0.05, 0.9], n_components=1, n_dims=1)
        self.assertEqual(sm1_q1.theta.size, 2)
        np.testing.assert_allclose(sm1_q1.normalized_weights, [1.0], atol=1e-12)
        R_q1 = self._assert_psd_and_unit_diag(sm1_q1, self.D1, 12)
        self.assertLess(float(R_q1.min()), 0.0)

        # Q=2 (1 identifiable free weight w_2, w_1=1 fixed): theta = [w_2, v_1, v_2, mu_1, mu_2]
        sm1 = SpectralMixture([0.6, 0.05, 0.08, 0.7, 1.6], n_components=2, n_dims=1)
        np.testing.assert_allclose(
            sm1.normalized_weights, [1.0 / 1.6, 0.6 / 1.6], atol=1e-12
        )
        R1 = self._assert_psd_and_unit_diag(sm1, self.D1, 12)
        self.assertLess(float(R1.min()), 0.0)

        # Q=2, D=2: (Q-1) + 2*Q*D = 1 + 8 = 9 params
        sm2 = SpectralMixture(
            [1.5, 0.04, 0.07, 0.06, 0.09, 0.8, 0.3, 1.1, 0.9],
            n_components=2,
            n_dims=2,
        )
        R2 = self._assert_psd_and_unit_diag(sm2, self.D2, 12)
        self.assertLess(float(R2.min()), 0.0)

    def test_analytic_grad_hessian_and_spatial_derivs_including_zero_lags(self):
        # Verify on lags INCLUDING d=0 and partial-zero coordinates [0, d2], [d1, 0]
        self._assert_grad_and_hess(SquarExp([0.7]), self.D1_with_zero)
        self._assert_grad_and_hess(SquarExp([0.4, 1.1]), self.D2_with_zero)

        self._assert_grad_and_hess(RatQuad([1.3, 0.9]), self.D1_with_zero)
        self._assert_grad_and_hess(RatQuad([1.1, 2.2, 0.8, 1.5]), self.D2_with_zero)

        # SpectralMixture Q=1 (no weight), Q=2 (1 free weight), and Q=3 (off-diagonal weight-weight Hessian)
        self._assert_grad_and_hess(
            SpectralMixture([0.07, 0.85], n_components=1, n_dims=1), self.D1_with_zero
        )
        self._assert_grad_and_hess(
            SpectralMixture([0.7, 0.06, 0.11, 0.5, 1.2], n_components=2, n_dims=1),
            self.D1_with_zero,
        )
        self._assert_grad_and_hess(
            SpectralMixture(
                [0.6, 1.3, 0.04, 0.07, 0.10, 0.4, 0.9, 1.6], n_components=3, n_dims=1
            ),
            self.D1_with_zero,
        )
        self._assert_grad_and_hess(
            SpectralMixture(
                [0.8, 0.05, 0.08, 0.04, 0.09, 0.6, 0.35, 1.0, 0.7],
                n_components=2,
                n_dims=2,
            ),
            self.D2_with_zero,
        )

        # Direct spatial derivative verification with signed dx (positive, negative, and zero)
        dx1 = np.array([[0.0], [0.4], [-0.8], [1.7], [-2.3]])
        dx2 = np.array([[0.0, 0.0], [0.5, -0.7], [-1.2, 0.0], [0.0, 0.9], [-0.4, -1.3]])
        self._assert_spatial_derivatives(SquarExp([0.7]), dx1)
        self._assert_spatial_derivatives(SquarExp([0.4, 1.1]), dx2)
        self._assert_spatial_derivatives(RatQuad([1.3, 0.9]), dx1)
        self._assert_spatial_derivatives(RatQuad([1.1, 2.2, 0.8, 1.5]), dx2)
        self._assert_spatial_derivatives(
            SpectralMixture([0.7, 0.06, 0.11, 0.5, 1.2], n_components=2, n_dims=1), dx1
        )
        self._assert_spatial_derivatives(
            SpectralMixture(
                [0.8, 0.05, 0.08, 0.04, 0.09, 0.6, 0.35, 1.0, 0.7],
                n_components=2,
                n_dims=2,
            ),
            dx2,
        )

    def test_squar_exp_equivalence_with_builtin_squar_exp(self):
        rng = np.random.default_rng(42)
        X = rng.uniform(0.0, 3.0, size=(18, 2))
        y = np.sin(X[:, 0]) + np.cos(1.5 * X[:, 1])
        xq = np.array([[0.6, 1.2], [2.1, 0.4]])

        sm_builtin = KRG(
            corr="squar_exp",
            theta0=[0.4, 0.9],
            poly="linear",
            hyper_opt="Cobyla",
            n_start=1,
            nugget=1e-5,
            seed=42,
            print_global=False,
        )
        sm_obj = KRG(
            corr=SquarExp([0.4, 0.9]),
            poly="linear",
            hyper_opt="Cobyla",
            n_start=1,
            nugget=1e-5,
            seed=42,
            print_global=False,
        )
        sm_builtin.set_training_values(X, y)
        sm_obj.set_training_values(X, y)
        sm_builtin.train()
        sm_obj.train()

        # Verify exact end-to-end equivalence using only KRG's public API
        np.testing.assert_allclose(
            sm_obj.optimal_theta, sm_builtin.optimal_theta, rtol=1e-8, atol=1e-8
        )
        self.assertAlmostEqual(
            float(np.asarray(sm_obj.optimal_rlf_value).ravel()[0]),
            float(np.asarray(sm_builtin.optimal_rlf_value).ravel()[0]),
            places=8,
        )
        np.testing.assert_allclose(
            sm_obj.predict_values(xq),
            sm_builtin.predict_values(xq),
            rtol=1e-8,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            sm_obj.predict_variances(xq),
            sm_builtin.predict_variances(xq),
            rtol=1e-8,
            atol=1e-8,
        )
        for kx in range(2):
            np.testing.assert_allclose(
                sm_obj.predict_derivatives(xq, kx),
                sm_builtin.predict_derivatives(xq, kx),
                rtol=1e-8,
                atol=1e-8,
            )

    def test_deepcopy_and_pickle_roundtrip(self):
        xt = np.linspace(-2.5, 2.5, 14).reshape(-1, 1)
        yt = np.sinc(xt).ravel()
        xq = np.array([[-1.2], [0.3], [1.8]])

        kernels = [
            SquarExp([0.6]),
            RatQuad([1.4, 0.7]),
            SpectralMixture([0.8, 0.05, 0.09, 0.6, 1.3], n_components=2, n_dims=1),
        ]
        for kern in kernels:
            # Direct kernel deepcopy and pickle round-trip
            k_copy = copy.deepcopy(kern)
            k_pkl = pickle.loads(pickle.dumps(kern))
            np.testing.assert_allclose(k_copy(self.D1), kern(self.D1), atol=1e-12)
            np.testing.assert_allclose(k_pkl(self.D1), kern(self.D1), atol=1e-12)
            if isinstance(kern, SpectralMixture):
                self.assertEqual(k_copy.n_components, kern.n_components)
                self.assertEqual(k_copy.n_dims, kern.n_dims)
                self.assertEqual(k_pkl.n_components, kern.n_components)
                self.assertEqual(k_pkl.n_dims, kern.n_dims)
                np.testing.assert_allclose(
                    k_pkl.normalized_weights, kern.normalized_weights, atol=1e-12
                )

            # Trained KRG pickle round-trip
            sm = KRG(
                corr=copy.deepcopy(kern),
                poly="constant",
                hyper_opt="Cobyla",
                n_start=1,
                nugget=1e-5,
                seed=42,
                print_global=False,
            )
            sm.set_training_values(xt, yt)
            sm.train()
            sm_pkl = pickle.loads(pickle.dumps(sm))
            np.testing.assert_allclose(
                sm_pkl.predict_values(xq), sm.predict_values(xq), atol=1e-12
            )
            np.testing.assert_allclose(
                sm_pkl.predict_variances(xq), sm.predict_variances(xq), atol=1e-12
            )

    def test_chunked_large_evaluation_consistency(self):
        # Verify N > 10_000 chunk boundary produces exact values & derivatives for all 3 kernels
        rng = np.random.default_rng(9)
        dx = rng.uniform(-2.0, 2.0, size=(10050, 2))
        d = np.abs(dx)
        sl = slice(9995, 10010)
        chunked_kernels = [
            SquarExp([0.5, 1.1]),
            RatQuad([1.2, 2.0, 0.8, 1.4]),
            SpectralMixture(
                [1.2, 0.05, 0.08, 0.04, 0.09, 0.6, 0.35, 1.0, 0.7],
                n_components=2,
                n_dims=2,
            ),
        ]
        for kern in chunked_kernels:
            r_all, dr_all = kern(d, derivative_params={"dx": dx})
            r_ref, dr_ref = kern(d[sl], derivative_params={"dx": dx[sl]})
            np.testing.assert_allclose(r_all[sl], r_ref, atol=1e-12)
            np.testing.assert_allclose(dr_all[sl], dr_ref, atol=1e-12)
            # Exercise first, middle (v), and last (mu/scale) parameters + Hessians across chunk boundary
            indices = sorted({0, kern.theta.size // 2, kern.theta.size - 1})
            for gi in indices:
                g_all = kern(d, grad_ind=gi)
                g_ref = kern(d[sl], grad_ind=gi)
                np.testing.assert_allclose(g_all[sl], g_ref, atol=1e-12)
                h_all = kern(d, grad_ind=gi, hess_ind=indices[-1])
                h_ref = kern(d[sl], grad_ind=gi, hess_ind=indices[-1])
                np.testing.assert_allclose(h_all[sl], h_ref, atol=1e-12)

    def test_krg_training_composition_and_predict_derivatives(self):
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
                    nugget=1e-5,
                    seed=42,
                    print_global=False,
                )
                sm.set_training_values(xt, yt)
                sm.train()
                yp = sm.predict_values(xq)
                self.assertEqual(yp.shape, (3, 1))
                self.assertTrue(np.all(np.isfinite(yp)))

                eps = 1e-5
                dy_ana = sm.predict_derivatives(xq, 0)
                dy_fd = (sm.predict_values(xq + eps) - sm.predict_values(xq - eps)) / (
                    2.0 * eps
                )
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

        # Composition with SMT Sum / Product operators including SpectralMixture, SquarExp & RatQuad
        k_comp_1 = (
            SquarExp([0.5]) * SquarSinExp([0.8, 1.5])
            + RatQuad([1.0, 1.0])
            + Matern32([0.5])
        )
        k_comp_sm = SpectralMixture(
            [0.7, 0.05, 0.08, 0.6, 1.2], n_components=2, n_dims=1
        ) * SquarExp([0.5]) + RatQuad([1.0, 1.0])
        for k_comp, expected_n_theta in ((k_comp_1, 6), (k_comp_sm, 8)):
            sm_c = KRG(
                corr=k_comp,
                poly="linear",
                hyper_opt="Cobyla",
                n_start=2,
                nugget=1e-5,
                seed=42,
                print_global=False,
            )
            sm_c.set_training_values(xt, yt)
            sm_c.train()
            self.assertEqual(len(sm_c.optimal_theta), expected_n_theta)
            # Verify KRG's Sum normalization yields unit correlation at d = 0
            self.assertAlmostEqual(
                float(sm_c.corr(np.zeros((1, 1)))[0, 0]), 1.0, places=12
            )
            yp_c = sm_c.predict_values(xq)
            self.assertEqual(yp_c.shape, (3, 1))
            self.assertTrue(np.all(np.isfinite(yp_c)))

        # 2D predict_derivatives check for SquarExp, RatQuad, and SpectralMixture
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
                nugget=1e-5,
                seed=42,
                print_global=False,
            )
            sm2.set_training_values(X2, y2)
            sm2.train()
            eps = 1e-5
            for kx in range(2):
                dx_step = np.zeros_like(xq2)
                dx_step[:, kx] = eps
                dy_ana = sm2.predict_derivatives(xq2, kx)
                dy_fd = (
                    sm2.predict_values(xq2 + dx_step)
                    - sm2.predict_values(xq2 - dx_step)
                ) / (2.0 * eps)
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

    def test_from_periodogram_frequency_recovery_grid_duplicates_and_errors(self):
        # 1. Exact frequency recovery on sin(2*pi*t): physical freq = 1.0 -> mu_std = 1.0 * std(t, ddof=1)
        t = np.linspace(0.0, 10.0, 80).reshape(-1, 1)
        y = np.sin(2.0 * np.pi * t).ravel()
        sm_k = SpectralMixture.from_periodogram(t, y, n_components=2)
        self.assertEqual(sm_k.n_components, 2)
        self.assertEqual(sm_k.theta.size, 5)  # (Q-1) + 2*Q*D = 1 + 4
        expected_mu = 1.0 * float(np.std(t, ddof=1))
        # theta layout: [w_2, v_1, v_2, mu_1, mu_2] -> dominant mu_1 is at index 3
        self.assertAlmostEqual(
            float(sm_k.theta[3]), expected_mu, delta=0.05 * expected_mu
        )

        # 2. Well-sampled 2D Cartesian grid (16x16 on [0, 4) with dt=0.25 -> exact FFT bin at f=1.0,
        #    Nyquist = 2.0 > 1.0) verifying duplicate-abscissa aggregation AND exact frequency recovery
        axis = np.linspace(0.0, 4.0, 16, endpoint=False)
        g1, g2 = np.meshgrid(axis, axis)
        X_grid = np.column_stack([g1.ravel(), g2.ravel()])
        y_grid = np.sin(2.0 * np.pi * X_grid[:, 0]) + 0.5 * np.cos(
            2.0 * np.pi * X_grid[:, 1]
        )
        sm_grid = SpectralMixture.from_periodogram(X_grid, y_grid, n_components=2)
        self.assertEqual(sm_grid.n_dims, 2)
        self.assertEqual(sm_grid.theta.size, 9)  # (2-1) + 2*2*2
        # theta layout: [w_2, v_{1,0}, v_{1,1}, v_{2,0}, v_{2,1}, mu_{1,0}, mu_{1,1}, mu_{2,0}, mu_{2,1}]
        exp_mu0 = 1.0 * float(np.std(X_grid[:, 0], ddof=1))
        exp_mu1 = 1.0 * float(np.std(X_grid[:, 1], ddof=1))
        self.assertAlmostEqual(float(sm_grid.theta[5]), exp_mu0, delta=0.05 * exp_mu0)
        self.assertAlmostEqual(float(sm_grid.theta[6]), exp_mu1, delta=0.05 * exp_mu1)

        # 3. Actionable warnings: high-frequency mu > 20 (default KRG upper bound) & short-series fallback
        t_hi = np.linspace(0.0, 25.0, 250).reshape(-1, 1)
        y_hi = np.sin(2.0 * np.pi * 3.5 * t_hi).ravel()
        with self.assertWarns(UserWarning) as cm_hi:
            sm_hi = SpectralMixture.from_periodogram(t_hi, y_hi, n_components=2)
        self.assertTrue(any("theta_bounds" in str(w.message) for w in cm_hi.warnings))
        self.assertGreater(float(np.max(sm_hi.theta[3:])), 20.0)

        t_short = np.linspace(0.0, 1.0, 5).reshape(-1, 1)
        with self.assertWarns(UserWarning) as cm_short:
            SpectralMixture.from_periodogram(
                t_short, np.sin(t_short).ravel(), n_components=2
            )
        self.assertTrue(any("fallback" in str(w.message) for w in cm_short.warnings))

        # 4. Validation errors including mismatched n_dims vs lag columns
        with self.assertRaises(ValueError):
            SpectralMixture([1.0, 2.0, 3.0], n_dims=1)
        with self.assertRaises(ValueError):
            SpectralMixture([0.05, 0.9], n_components=1, n_dims=1)(self.D2)
        with self.assertRaises(ValueError):
            RatQuad([1.0, 2.0, 3.0])(self.D1)
        with self.assertRaises(ValueError):
            SquarExp([1.0, 2.0])(self.D1)

    def test_wendland_compact_support_psd_and_derivatives(self):
        rng = np.random.default_rng(17)
        X4 = rng.uniform(0.0, 2.0, size=(12, 4))
        D4 = np.abs(X4[:, None, :] - X4[None, :, :]).reshape(-1, 4)

        # PSD & unit diagonal in 1D, 2D, and 4D for both C^2 and C^4
        for smoothness in (2, 4):
            self._assert_psd_and_unit_diag(
                Wendland([0.4], smoothness=smoothness), self.D1, 12
            )
            self._assert_psd_and_unit_diag(
                Wendland([0.3, 0.5], smoothness=smoothness), self.D2, 12
            )
            self._assert_psd_and_unit_diag(
                Wendland([0.25, 0.35, 0.45, 0.2], smoothness=smoothness), D4, 12
            )

        # Verify exact textbook polynomial formulas across dimensions
        d1 = np.array([[0.0], [0.5], [1.0], [1.5]])
        u1 = np.sqrt(0.64) * d1[:, 0]  # theta=0.64 -> sqrt(theta)=0.8
        om1 = np.maximum(1.0 - u1, 0.0)
        np.testing.assert_allclose(
            Wendland([0.64], smoothness=2)(d1).ravel(),
            (om1**3) * (3.0 * u1 + 1.0),
            atol=1e-14,
        )
        d2 = np.array([[0.0, 0.0], [0.3, 0.4], [0.6, 0.8], [1.2, 0.5]])
        u2 = np.sqrt(d2[:, 0] ** 2 + d2[:, 1] ** 2)
        om2 = np.maximum(1.0 - u2, 0.0)
        np.testing.assert_allclose(
            Wendland([1.0, 1.0], smoothness=2)(d2).ravel(),
            (om2**4) * (4.0 * u2 + 1.0),
            atol=1e-14,
        )
        np.testing.assert_allclose(
            Wendland([1.0, 1.0], smoothness=4)(d2).ravel(),
            (om2**6) * ((35.0 / 3.0) * u2**2 + 6.0 * u2 + 1.0),
            atol=1e-14,
        )
        # 4D C^4: m = floor(4/2) + 5 = 7 -> (1 - u)_+^7 * (16 u^2 + 7 u + 1)
        d4_pt = np.array([[0.2, 0.2, 0.2, 0.2], [1.0, 1.0, 0.0, 0.0]])
        u4 = np.sqrt(np.sum(d4_pt**2, axis=1))
        om4 = np.maximum(1.0 - u4, 0.0)
        np.testing.assert_allclose(
            Wendland([1.0, 1.0, 1.0, 1.0], smoothness=4)(d4_pt).ravel(),
            (om4**7) * (16.0 * u4**2 + 7.0 * u4 + 1.0),
            atol=1e-14,
        )

        # Exact compact support: value, grad, hess, and spatial derivs are identically 0 for u >= 1
        d_out = np.array([[1.0, 0.0], [0.6, 0.8], [1.5, 2.0]])
        for sm_ord in (2, 4):
            wk = Wendland([1.0, 1.0], smoothness=sm_ord)
            r_o, dr_o = wk(d_out, derivative_params={"dx": d_out})
            np.testing.assert_array_equal(r_o, 0.0)
            np.testing.assert_array_equal(dr_o, 0.0)
            for i in range(2):
                np.testing.assert_array_equal(wk(d_out, grad_ind=i), 0.0)
                for j in range(2):
                    np.testing.assert_array_equal(
                        wk(d_out, grad_ind=i, hess_ind=j), 0.0
                    )

        # Analytic grad, Hessian, and spatial derivatives including d=0, partial zeros, interior, exterior
        d1_mix = np.array([[0.0], [0.2], [0.7], [1.5]])
        d2_mix = np.array([[0.0, 0.0], [0.0, 0.6], [0.5, 0.0], [0.3, 0.4], [1.3, 0.9]])
        dx1 = np.array([[0.0], [0.3], [-0.6], [1.8], [-2.1]])
        dx2 = np.array([[0.0, 0.0], [0.3, -0.4], [-0.5, 0.0], [0.0, 0.6], [-1.2, 1.1]])
        for sm_ord in (2, 4):
            self._assert_grad_and_hess(Wendland([0.45], smoothness=sm_ord), d1_mix)
            self._assert_grad_and_hess(Wendland([0.4, 0.6], smoothness=sm_ord), d2_mix)
            self._assert_spatial_derivatives(Wendland([0.45], smoothness=sm_ord), dx1)
            self._assert_spatial_derivatives(
                Wendland([0.4, 0.6], smoothness=sm_ord), dx2
            )

        # Structural equality & validation
        self.assertEqual(Wendland([0.5], smoothness=2), Wendland([0.5], smoothness=2))
        self.assertNotEqual(
            Wendland([0.5], smoothness=2), Wendland([0.5], smoothness=4)
        )
        for bad_sm in (0, 1, 3, 6, True):
            with self.assertRaises(ValueError):
                Wendland([0.5], smoothness=bad_sm)
        with self.assertRaises(ValueError):
            Wendland([0.5, 0.6])(self.D1)
        with self.assertRaises(IndexError):
            Wendland([0.5])(self.D1, grad_ind=1)
        with self.assertRaises(IndexError):
            Wendland([0.5])(self.D1, grad_ind=0, hess_ind=1)

    def test_cosine_and_sinc_psd_zeros_and_derivatives(self):
        # PSD, unit diagonal, and negative correlations
        for kern in (Cosine([0.7]), Sinc([0.9])):
            R = self._assert_psd_and_unit_diag(kern, self.D1, 12)
            self.assertLess(float(R.min()), 0.0)
        for kern in (Cosine([0.6, 1.1]), Sinc([0.8, 1.2])):
            R = self._assert_psd_and_unit_diag(kern, self.D2, 12)
            self.assertLess(float(R.min()), 0.0)

        # Include exact zero lags, tiny lags (Sinc Taylor branch |t| <= 1e-4), and exact zeros of cos/sinc
        d1_special = np.array([[0.0], [1e-6], [0.25], [0.5], [1.0], [1.7]])
        d2_special = np.array(
            [
                [0.0, 0.0],
                [1e-6, 0.0],
                [0.0, 1e-6],
                [0.25, 0.7],  # cos(2*pi*1*0.25) = 0
                [1.0, 0.6],  # sinc(1*1.0) = 0
                [0.4, 1.0],  # sinc(1*1.0) = 0 in dim 1
                [0.8, 1.3],
            ]
        )
        dx1 = np.array([[0.0], [1e-6], [-0.25], [0.5], [-1.0], [1.7]])
        dx2 = np.array(
            [[0.0, 0.0], [1e-6, -0.5], [-0.25, 0.7], [1.0, -0.6], [-0.4, 1.0]]
        )
        for k1, k2 in (
            (Cosine([1.0]), Cosine([1.0, 0.8])),
            (Sinc([1.0]), Sinc([1.0, 1.0])),
        ):
            self._assert_grad_and_hess(k1, d1_special)
            self._assert_grad_and_hess(k2, d2_special)
            self._assert_spatial_derivatives(k1, dx1)
            self._assert_spatial_derivatives(k2, dx2)

        # Validation
        for cls in (Cosine, Sinc):
            with self.assertRaises(ValueError):
                cls([0.5, 0.6])(self.D1)
            with self.assertRaises(IndexError):
                cls([0.5])(self.D1, grad_ind=1)
            with self.assertRaises(IndexError):
                cls([0.5])(self.D1, grad_ind=0, hess_ind=1)

    def test_bochner_kernel_spectral_integrals_and_derivatives(self):
        # 1. Bochner integral of Gaussian spectral density matches SquarExp to machine precision
        ell = 0.7
        k_gauss_boch = BochnerKernel.from_spectral_density(
            lambda w: np.exp(-2.0 * (np.pi**2) * (ell**2) * (w[:, 0] ** 2)),
            omega_max=3.5,
            n_quad=48,
            n_dims=1,
        )
        k_se_ref = SquarExp([1.0 / (2.0 * ell**2)])
        np.testing.assert_allclose(k_gauss_boch(self.D1), k_se_ref(self.D1), atol=1e-12)

        # 2. Bochner integral of boxcar spectral density on [0, 0.5] matches Sinc([1.0]) to machine precision
        k_box_boch = BochnerKernel.from_spectral_density(
            lambda w: np.ones(w.shape[0]),
            omega_max=0.5,
            n_quad=32,
            n_dims=1,
        )
        np.testing.assert_allclose(
            k_box_boch(self.D1), Sinc([1.0])(self.D1), atol=1e-12
        )

        # 3. Bochner integral of 1D Student-t spectral density (nu=3/2) approximates Matern32([1.0])
        k_m32_boch = BochnerKernel.from_spectral_density(
            lambda w: (1.0 + ((2.0 * np.pi * w[:, 0]) ** 2) / 3.0) ** (-2.0),
            omega_max=25.0,
            n_quad=128,
            n_dims=1,
        )
        np.testing.assert_allclose(
            k_m32_boch(self.D1), Matern32([1.0])(self.D1), atol=1e-3
        )

        # 4. 2D separable Gaussian spectral density matches 2D SquarExp (uniform & heterogeneous n_quad)
        ell1, ell2 = 0.8, 0.5
        k_se2_ref = SquarExp([1.0 / (2.0 * ell1**2), 1.0 / (2.0 * ell2**2)])
        for nq_2d in (36, [30, 38]):
            k_2d_boch = BochnerKernel.from_spectral_density(
                lambda w: np.exp(
                    -2.0 * (np.pi**2) * ((ell1 * w[:, 0]) ** 2 + (ell2 * w[:, 1]) ** 2)
                ),
                omega_max=[1.9, 3.0],
                n_quad=nq_2d,
                n_dims=2,
            )
            np.testing.assert_allclose(
                k_2d_boch(self.D2), k_se2_ref(self.D2), atol=1e-10
            )

        # 5. PSD, unit diagonal, negative correlations, analytic grad/Hessian/spatial derivs
        k_disc_1d = BochnerKernel([0.4, 1.2, 2.1], [0.5, 0.3, 0.2], theta=[0.9])
        R1 = self._assert_psd_and_unit_diag(k_disc_1d, self.D1, 12)
        self.assertLess(float(R1.min()), 0.0)
        np.testing.assert_allclose(k_disc_1d.normalized_weights, [0.5, 0.3, 0.2])

        k_disc_2d = BochnerKernel(
            [[0.3, 0.8], [1.1, 0.4], [0.6, 1.4]],
            [0.4, 0.35, 0.25],
            theta=[0.8, 1.2],
        )
        R2 = self._assert_psd_and_unit_diag(k_disc_2d, self.D2, 12)
        self.assertLess(float(R2.min()), 0.0)

        self._assert_grad_and_hess(k_disc_1d, self.D1_with_zero)
        self._assert_grad_and_hess(k_disc_2d, self.D2_with_zero)
        dx1 = np.array([[0.0], [0.4], [-0.9], [1.6]])
        dx2 = np.array([[0.0, 0.0], [0.5, -0.7], [-1.1, 0.0], [0.0, 0.8]])
        self._assert_spatial_derivatives(k_disc_1d, dx1)
        self._assert_spatial_derivatives(k_disc_2d, dx2)

        # Equality & validation
        self.assertEqual(
            k_disc_1d, BochnerKernel([0.4, 1.2, 2.1], [0.5, 0.3, 0.2], theta=[0.9])
        )
        self.assertNotEqual(
            k_disc_1d, BochnerKernel([0.4, 1.2, 2.2], [0.5, 0.3, 0.2], theta=[0.9])
        )
        with self.assertRaises(ValueError):
            BochnerKernel([0.5, 1.0], [-0.1, 1.0])
        with self.assertRaises(ValueError):
            BochnerKernel([0.5, 1.0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            BochnerKernel([0.5, 1.0], [1.0])
        with self.assertRaises(ValueError):
            BochnerKernel([0.5, 1.0], [0.5, 0.5], theta=[1.0, 2.0])
        with self.assertRaises(ValueError):
            k_disc_1d(self.D2)
        with self.assertRaises(ValueError):
            BochnerKernel.from_spectral_density(lambda w: -np.ones(w.shape[0]), 1.0)
        with self.assertRaises(ValueError):
            BochnerKernel.from_spectral_density(
                lambda w: np.ones(w.shape[0]), 1.0, n_quad=100, n_dims=3
            )

    def test_wendland_cosine_sinc_bochner_krg_chunking_composition_and_pickle(self):
        rng = np.random.default_rng(23)
        # 1. Chunking consistency across N = 10_050 rows
        dx = rng.uniform(-2.0, 2.0, size=(10050, 2))
        d = np.abs(dx)
        sl = slice(9995, 10010)
        for kern in (
            Wendland([0.4, 0.5], smoothness=2),
            Wendland([0.4, 0.5], smoothness=4),
            Cosine([0.6, 0.9]),
            Sinc([0.7, 1.1]),
            BochnerKernel(
                [[0.3, 0.7], [0.9, 0.4], [0.5, 1.2]], [0.5, 0.3, 0.2], [0.8, 1.1]
            ),
        ):
            r_all, dr_all = kern(d, derivative_params={"dx": dx})
            r_ref, dr_ref = kern(d[sl], derivative_params={"dx": dx[sl]})
            np.testing.assert_allclose(r_all[sl], r_ref, atol=1e-12)
            np.testing.assert_allclose(dr_all[sl], dr_ref, atol=1e-12)
            np.testing.assert_allclose(
                kern(d, grad_ind=0)[sl], kern(d[sl], grad_ind=0), atol=1e-12
            )
            np.testing.assert_allclose(
                kern(d, grad_ind=0, hess_ind=1)[sl],
                kern(d[sl], grad_ind=0, hess_ind=1),
                atol=1e-12,
            )

        # 2. End-to-end 1D KRG training, derivatives, composition, and pickle round-trip
        xt = np.linspace(-2.5, 2.5, 16).reshape(-1, 1)
        yt = np.sinc(xt).ravel()
        xq = np.array([[-1.3], [0.25], [1.6]])

        k_boch = BochnerKernel.from_spectral_density(
            lambda w: np.exp(-2.0 * (np.pi**2) * (w[:, 0] ** 2)),
            omega_max=2.5,
            n_quad=24,
            n_dims=1,
        )
        factories = [
            lambda: Wendland([0.4], smoothness=2),
            lambda: Wendland([0.4], smoothness=4),
            lambda: Cosine([0.6]),
            lambda: Sinc([0.8]),
            lambda: copy.deepcopy(k_boch),
            lambda: WeightedSum(
                [Wendland([0.4], smoothness=4) * Cosine([0.6]), Sinc([0.8])]
            ),
        ]
        for make_kern in factories:
            sm = KRG(
                corr=make_kern(),
                poly="constant",
                hyper_opt="Cobyla",
                n_start=2,
                nugget=1e-5,
                seed=42,
                print_global=False,
            )
            sm.set_training_values(xt, yt)
            sm.train()
            yp = sm.predict_values(xq)
            self.assertEqual(yp.shape, (3, 1))
            self.assertTrue(np.all(np.isfinite(yp)))

            eps = 1e-5
            dy_ana = sm.predict_derivatives(xq, 0)
            dy_fd = (sm.predict_values(xq + eps) - sm.predict_values(xq - eps)) / (
                2.0 * eps
            )
            np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

            sm_pkl = pickle.loads(pickle.dumps(sm))
            np.testing.assert_allclose(sm_pkl.predict_values(xq), yp, atol=1e-12)
            np.testing.assert_allclose(
                sm_pkl.predict_variances(xq), sm.predict_variances(xq), atol=1e-12
            )

        # 3. 2D KRG predict_derivatives verification
        X2 = rng.uniform(0.0, 2.0, size=(20, 2))
        y2 = np.sin(2.0 * X2[:, 0]) * np.cos(1.5 * X2[:, 1])
        xq2 = np.array([[0.5, 1.1], [1.4, 0.6]])
        for make_kern in (
            lambda: Wendland([0.4, 0.4], smoothness=4),
            lambda: Sinc([0.7, 0.7]),
            lambda: BochnerKernel([[0.3, 0.6], [0.8, 0.4]], [0.6, 0.4], [0.7, 0.7]),
        ):
            sm2 = KRG(
                corr=make_kern(),
                poly="constant",
                hyper_opt="Cobyla",
                n_start=1,
                nugget=1e-5,
                seed=42,
                print_global=False,
            )
            sm2.set_training_values(X2, y2)
            sm2.train()
            eps = 1e-5
            for kx in range(2):
                step = np.zeros_like(xq2)
                step[:, kx] = eps
                dy_ana = sm2.predict_derivatives(xq2, kx)
                dy_fd = (
                    sm2.predict_values(xq2 + step) - sm2.predict_values(xq2 - step)
                ) / (2.0 * eps)
                np.testing.assert_allclose(dy_ana, dy_fd, rtol=1e-4, atol=1e-4)

        # 4. Mercer / Karhunen-Loeve Nystrom sampling works with Wendland and BochnerKernel
        x_grid, w_grid = gauss_legendre_grid(np.array([[-2.5], [2.5]]), 20)
        for make_kern in (
            lambda: Wendland([0.4], smoothness=4),
            lambda: copy.deepcopy(k_boch),
        ):
            sm_kl = KRG(
                corr=make_kern(),
                poly="constant",
                hyper_opt="Cobyla",
                n_start=1,
                nugget=1e-5,
                seed=42,
                print_global=False,
            )
            sm_kl.set_training_values(xt, yt)
            sm_kl.train()
            eigvals, eigvecs, M = eig_grid(sm_kl, x_grid, w_grid)
            self.assertEqual(eigvals.shape[0], 20)
            self.assertGreaterEqual(M, 1)
            self.assertTrue(np.all(np.isfinite(eigvals)))
            traj = sample_eigen(
                sm_kl, xq, eigvals, eigvecs, x_grid, w_grid, M, n_traj=3
            )
            self.assertEqual(traj.shape, (3, 3))
            self.assertTrue(np.all(np.isfinite(traj)))


if __name__ == "__main__":
    unittest.main()
