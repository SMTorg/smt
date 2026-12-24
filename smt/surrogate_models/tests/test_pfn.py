"""Unit and integration tests for the PFN (Prior-Data Fitted Network) surrogate wrapper."""

import os
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as SkRBF

from smt.applications import EGO
from smt.design_space import (
    CategoricalVariable,
    DesignSpace,
    FloatVariable,
    IntegerVariable,
    OrdinalVariable,
)
from smt.surrogate_models import PFN
from smt.surrogate_models.pfn import (
    PANDAS_AVAILABLE,
    TABICL_AVAILABLE,
    _bar_distribution_ei,
    _bar_distribution_moments,
    _bar_distribution_quantiles,
    _gaussian_ei,
    _quantiles_to_ei,
    _quantiles_to_mean_variance,
)
from smt.utils.sm_test_case import SMTestCase


def _encode_mock_X(X):
    """Convert numeric array or mixed pandas DataFrame to float matrix for mocks."""
    if hasattr(X, "dtypes"):
        cols = []
        for col in X.columns:
            s = X[col]
            if hasattr(s, "cat"):
                cols.append(s.cat.codes.to_numpy(dtype=float))
            else:
                cols.append(s.to_numpy(dtype=float))
        return np.column_stack(cols)
    return np.atleast_2d(np.asarray(X, dtype=float))


class _MockTabICLRegressor:
    """Faithful mock of TabICLRegressor's fit/predict(output_type, alphas) API."""

    def __init__(self, n_estimators=8, random_state=None, device=None, model_path=None):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.device = device
        self.model_path = model_path
        self.seen_X_fit = None
        self.seen_X_predict = None

    def fit(self, X, y):
        self.seen_X_fit = X
        self._X = _encode_mock_X(X)
        self._y = np.asarray(y, dtype=float).ravel()
        return self

    def _mean_std(self, X):
        self.seen_X_predict = X
        Xq = _encode_mock_X(X)
        dists = np.linalg.norm(Xq[:, None, :] - self._X[None, :, :], axis=2)
        w = np.exp(-0.5 * (dists**2)) + 1e-12
        w /= np.sum(w, axis=1, keepdims=True)
        mu = w @ self._y
        min_d = np.min(dists, axis=1)
        std = 0.05 + 0.4 * (1.0 - np.exp(-0.5 * min_d**2))
        return mu, std

    def predict(self, X, output_type="mean", alphas=None):
        mu, std = self._mean_std(X)
        if output_type == "mean":
            return mu
        if output_type == "variance":
            return std**2
        if output_type == "median":
            return mu
        if output_type == "quantiles":
            a = np.asarray(alphas, dtype=float)
            return mu[:, None] + std[:, None] * norm.ppf(a)[None, :]
        raise ValueError(f"Unsupported output_type={output_type!r}")


class _MockTabDPTRegressor:
    """Faithful mock of TabDPT 1.3 Regressor returning FullPrediction(logits, borders)."""

    def __init__(self, device=None, model_weight_path=None):
        self.device = device
        self.model_weight_path = model_weight_path
        self._borders = np.linspace(-3.0, 5.0, 81)

    def fit(self, X, y):
        self._X = _encode_mock_X(X)
        self._y = np.asarray(y, dtype=float).ravel()
        return self

    def _logits(self, X):
        Xq = _encode_mock_X(X)
        dists = np.linalg.norm(Xq[:, None, :] - self._X[None, :, :], axis=2)
        w = np.exp(-(dists**2)) + 1e-12
        w /= np.sum(w, axis=1, keepdims=True)
        mu = w @ self._y
        std = 0.25 + 0.3 * np.min(dists, axis=1)
        centers = 0.5 * (self._borders[:-1] + self._borders[1:])
        return -0.5 * ((centers[None, :] - mu[:, None]) / std[:, None]) ** 2

    def predict(self, X, output_type="mean"):
        logits = self._logits(X)
        if output_type == "full":
            return {"logits": logits, "borders": self._borders}
        if output_type == "mean":
            mean, _ = _bar_distribution_moments(logits, self._borders)
            return mean
        raise ValueError(f"Unsupported output_type={output_type!r}")


class _MockCriterion:
    def __init__(self, borders):
        self.borders = borders

    def variance(self, logits):
        _, var = _bar_distribution_moments(logits, self.borders)
        return var


class _MockTabPFNRegressor:
    """Faithful mock of TabPFNRegressor (list[ndarray] quantiles & full criterion dict)."""

    def __init__(
        self,
        categorical_features_indices=None,
        device=None,
        model_path=None,
        random_state=None,
    ):
        self.categorical_features_indices = categorical_features_indices
        self.device = device
        self.model_path = model_path
        self.random_state = random_state
        self._borders = np.linspace(-4.0, 4.0, 65)

    def fit(self, X, y):
        self._X = _encode_mock_X(X)
        self._y = np.asarray(y, dtype=float).ravel()
        return self

    def _logits(self, X):
        Xq = _encode_mock_X(X)
        mu = np.mean(self._y) + 0.2 * np.sum(Xq, axis=1)
        centers = 0.5 * (self._borders[:-1] + self._borders[1:])
        return -0.5 * ((centers[None, :] - mu[:, None]) / 0.5) ** 2

    def predict(self, X, output_type="mean", quantiles=None):
        logits = self._logits(X)
        mean, _ = _bar_distribution_moments(logits, self._borders)
        if output_type == "mean":
            return mean
        if output_type == "quantiles":
            q_mat = _bar_distribution_quantiles(logits, self._borders, quantiles)
            return [q_mat[:, k] for k in range(q_mat.shape[1])]
        if output_type == "full":
            return {
                "mean": mean,
                "logits": logits,
                "criterion": _MockCriterion(self._borders),
            }
        raise ValueError(f"Unsupported output_type={output_type!r}")


class _PointOnlyRegressor:
    """Point-only estimator without variance/quantile support."""

    def fit(self, X, y):
        self._mean = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self._mean, dtype=float)


class TestPFN(SMTestCase):
    def test_bar_and_quantile_distribution_math_exactness(self):
        # 1. Exact single uniform bin [2, 6]: mean=4, var=(4^2)/12, exact quantiles & EI
        borders = np.array([2.0, 6.0])
        logits = np.array([[0.0]])
        mean, var = _bar_distribution_moments(logits, borders)
        np.testing.assert_allclose(mean, [4.0], atol=1e-14)
        np.testing.assert_allclose(var, [16.0 / 12.0], atol=1e-14)

        q = _bar_distribution_quantiles(logits, borders, [0.25, 0.5, 0.75])
        np.testing.assert_allclose(q, [[3.0, 4.0, 5.0]], atol=1e-14)

        # EI for U(2, 6): below 2 -> 0; at 4 -> (4-2)^2 / (2*4) = 0.5; at 8 -> 8 - 4 = 4.0
        np.testing.assert_allclose(
            _bar_distribution_ei(logits, borders, 1.5), [0.0], atol=1e-14
        )
        np.testing.assert_allclose(
            _bar_distribution_ei(logits, borders, 4.0), [0.5], atol=1e-14
        )
        np.testing.assert_allclose(
            _bar_distribution_ei(logits, borders, 8.0), [4.0], atol=1e-14
        )

        # 2. Dense Gaussian histogram matches closed-form Gaussian moments, quantiles & EI
        mu_true, sig_true = 1.2, 0.6
        edges = np.linspace(mu_true - 6 * sig_true, mu_true + 6 * sig_true, 401)
        centers = 0.5 * (edges[:-1] + edges[1:])
        g_logits = (-0.5 * ((centers - mu_true) / sig_true) ** 2)[None, :]
        m_bar, v_bar = _bar_distribution_moments(g_logits, edges)
        np.testing.assert_allclose(m_bar, [mu_true], atol=1e-5)
        np.testing.assert_allclose(v_bar, [sig_true**2], atol=1e-4)

        for f_min in (0.4, 1.2, 2.0):
            ei_bar = _bar_distribution_ei(g_logits, edges, f_min)
            ei_exact = _gaussian_ei(np.array([mu_true]), np.array([sig_true**2]), f_min)
            np.testing.assert_allclose(ei_bar, ei_exact, rtol=1e-3, atol=1e-4)

        # 3. Quantile grid moments and piecewise-linear EI match Gaussian truth
        alphas = np.linspace(0.005, 0.995, 199)
        q_gauss = (mu_true + sig_true * norm.ppf(alphas))[None, :]
        m_q, v_q = _quantiles_to_mean_variance(q_gauss, alphas)
        np.testing.assert_allclose(m_q, [mu_true], atol=1e-4)
        np.testing.assert_allclose(v_q, [sig_true**2], rtol=2e-2)
        for f_min in (0.4, 1.2, 2.0):
            ei_q = _quantiles_to_ei(q_gauss, alphas, f_min)
            ei_exact = _gaussian_ei(np.array([mu_true]), np.array([sig_true**2]), f_min)
            np.testing.assert_allclose(ei_q, ei_exact, rtol=2e-2, atol=1e-3)

        # 4. Bimodal / skewed non-Gaussian bar EI beats Gaussian EI check (exact vs Monte Carlo)
        bi_edges = np.array([0.0, 1.0, 2.0, 9.0, 10.0])
        bi_logits = np.log(
            np.array([[0.5, 1e-12, 1e-12, 0.5]])
        )  # 50% U(0,1), 50% U(9,10)
        # For f_min = 1.0: exact EI = 0.5 * (1.0 - 0.5) + 0.5 * 0 = 0.25
        np.testing.assert_allclose(
            _bar_distribution_ei(bi_logits, bi_edges, 1.0), [0.25], atol=1e-10
        )

    def test_all_backend_protocols_and_multioutput(self):
        rng = np.random.default_rng(0)
        xt = rng.uniform(0.0, 2.0, size=(15, 2))
        yt_1 = (np.sin(xt[:, 0]) + 0.5 * xt[:, 1]).reshape(-1, 1)
        yt_2 = np.column_stack([yt_1[:, 0], np.cos(xt[:, 0]) - xt[:, 1]])
        xq = rng.uniform(0.0, 2.0, size=(6, 2))

        estimators = [
            ("tabicl-mock", _MockTabICLRegressor()),
            ("tabdpt-mock", _MockTabDPTRegressor()),
            ("tabpfn-mock", _MockTabPFNRegressor()),
            (
                "sklearn-gp",
                GaussianProcessRegressor(kernel=SkRBF(), alpha=1e-3, random_state=0),
            ),
            ("factory", lambda: _MockTabICLRegressor(n_estimators=4)),
        ]
        for label, est in estimators:
            with self.subTest(estimator=label):
                # Single-output
                sm = PFN(estimator=est, print_global=False)
                sm.set_training_values(xt, yt_1)
                sm.train()
                y_val = sm.predict_values(xq)
                y_var = sm.predict_variances(xq)
                y_q = sm.predict_quantiles(xq, alphas=[0.1, 0.5, 0.9])
                y_ei = sm.predict_ei(xq)

                self.assertEqual(y_val.shape, (6, 1))
                self.assertEqual(y_var.shape, (6, 1))
                self.assertEqual(y_q.shape, (6, 3))
                self.assertEqual(y_ei.shape, (6, 1))
                self.assertTrue(np.all(y_var >= 0.0))
                self.assertTrue(np.all(y_ei >= 0.0))
                self.assertTrue(np.all(y_q[:, 0] <= y_q[:, 1] + 1e-10))
                self.assertTrue(np.all(y_q[:, 1] <= y_q[:, 2] + 1e-10))

                # Multi-output
                sm2 = PFN(estimator=est, print_global=False)
                sm2.set_training_values(xt, yt_2)
                sm2.train()
                self.assertEqual(sm2.predict_values(xq).shape, (6, 2))
                self.assertEqual(sm2.predict_variances(xq).shape, (6, 2))
                self.assertEqual(
                    sm2.predict_quantiles(xq, alphas=[0.2, 0.8]).shape, (6, 2, 2)
                )
                self.assertEqual(sm2.predict_ei(xq, f_min=[0.0, -0.5]).shape, (6, 2))

    def test_mixed_design_space_ordinal_and_categorical_routing(self):
        ds = DesignSpace(
            [
                FloatVariable(0.0, 10.0),
                IntegerVariable(1, 5),
                OrdinalVariable([0.0625, 0.125, 0.25, 0.5]),
                CategoricalVariable(["steel", "aluminum", "titanium"]),
            ]
        )
        # Encoded SMT folded space: col2 in {0..3}, col3 in {0..2}
        xt = np.array(
            [
                [1.0, 2.0, 0.0, 0.0],
                [3.5, 4.0, 1.0, 1.0],
                [6.0, 1.0, 2.0, 2.0],
                [8.5, 5.0, 3.0, 0.0],
                [2.2, 3.0, 1.0, 2.0],
                [7.1, 2.0, 3.0, 1.0],
            ]
        )
        yt = (xt[:, 0] * 0.1 + xt[:, 2] - 0.5 * xt[:, 3]).reshape(-1, 1)
        xq = np.array([[4.0, 3.0, 2.1, 1.9], [9.0, 1.0, 0.2, 0.1]])

        mock_icl = _MockTabICLRegressor()
        sm = PFN(design_space=ds, estimator=mock_icl, print_global=False)
        sm.set_training_values(xt, yt)
        sm.train()
        _ = sm.predict_values(xq)

        fitted_est = sm._models[0]
        if PANDAS_AVAILABLE:
            df_fit = fitted_est.seen_X_fit
            self.assertTrue(hasattr(df_fit, "dtypes"))
            # Categorical column (col 3) is unordered pandas Categorical with string labels
            self.assertTrue(hasattr(df_fit["x3"], "cat"))
            self.assertFalse(df_fit["x3"].cat.ordered)
            self.assertEqual(
                list(df_fit["x3"].cat.categories), ["steel", "aluminum", "titanium"]
            )
            self.assertEqual(
                list(df_fit["x3"]),
                ["steel", "aluminum", "titanium", "steel", "titanium", "aluminum"],
            )
            # Ordinal column (col 2) mapped to exact physical numeric gauge values
            np.testing.assert_allclose(
                df_fit["x2"].to_numpy(), [0.0625, 0.125, 0.25, 0.5, 0.125, 0.5]
            )
            # Query projection rounds 2.1 -> idx 2 (0.25) and 1.9 -> idx 2 ("titanium")
            df_q = fitted_est.seen_X_predict
            np.testing.assert_allclose(df_q["x2"].to_numpy(), [0.25, 0.0625])
            self.assertEqual(list(df_q["x3"]), ["titanium", "steel"])

        # Numeric encoding mode keeps float64 ndarray and projects categorical/ordinal levels
        sm_num = PFN(
            design_space=ds,
            estimator=_MockTabICLRegressor(),
            categorical_encoding="numeric",
            print_global=False,
        )
        sm_num.set_training_values(xt, yt)
        sm_num.train()
        _ = sm_num.predict_values(xq)
        arr_q = sm_num._models[0].seen_X_predict
        self.assertIsInstance(arr_q, np.ndarray)
        np.testing.assert_allclose(arr_q[:, 2], [0.25, 0.0625])
        np.testing.assert_allclose(arr_q[:, 3], [2.0, 0.0])

        # Explicit categorical_features without DesignSpace
        sm_cf = PFN(
            categorical_features=[3],
            estimator=_MockTabICLRegressor(),
            print_global=False,
        )
        sm_cf.set_training_values(xt, yt)
        sm_cf.train()
        self.assertEqual(sm_cf._cat_indices, (3,))

    def test_backend_auto_resolution_and_constructor_wiring(self):
        xt = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
        yt = np.array([[0.0], [1.0], [0.5], [0.8]])
        ds = DesignSpace([FloatVariable(0.0, 2.0), CategoricalVariable(["a", "b"])])

        # Default "auto" prefers BSD-3-Clause tabicl when available
        with (
            mock.patch("smt.surrogate_models.pfn.TABICL_AVAILABLE", True),
            mock.patch(
                "smt.surrogate_models.pfn.TabICLRegressor", _MockTabICLRegressor
            ),
        ):
            sm = PFN(
                backend="auto",
                device="cpu",
                checkpoint_path="/tmp/fake_ckpt.ckpt",
                seed=123,
                estimator_kwargs={"n_estimators": 4},
                print_global=False,
            )
            sm.set_training_values(xt, yt)
            sm.train()
            self.assertEqual(sm._resolved_backend, "tabicl")
            est = sm._models[0]
            self.assertEqual(est.n_estimators, 4)
            self.assertEqual(est.device, "cpu")
            self.assertEqual(est.model_path, "/tmp/fake_ckpt.ckpt")
            self.assertEqual(est.random_state, 123)
            # Options remain unmutated after training
            self.assertEqual(sm.options["backend"], "auto")

        # TabPFN backend forwards categorical_features_indices from DesignSpace
        with (
            mock.patch("smt.surrogate_models.pfn.TABPFN_AVAILABLE", True),
            mock.patch(
                "smt.surrogate_models.pfn.TabPFNRegressor", _MockTabPFNRegressor
            ),
        ):
            sm_tp = PFN(backend="tabpfn", design_space=ds, print_global=False)
            sm_tp.set_training_values(xt, yt)
            sm_tp.train()
            self.assertEqual(sm_tp._models[0].categorical_features_indices, [1])

        # Clear RuntimeError when no backend is installed
        with (
            mock.patch("smt.surrogate_models.pfn.TABICL_AVAILABLE", False),
            mock.patch("smt.surrogate_models.pfn.TABDPT_AVAILABLE", False),
            mock.patch("smt.surrogate_models.pfn.MITRA_AVAILABLE", False),
            mock.patch("smt.surrogate_models.pfn.TABPFN_AVAILABLE", False),
        ):
            sm_none = PFN(print_global=False)
            sm_none.set_training_values(xt, yt)
            with self.assertRaisesRegex(RuntimeError, "No PFN backend is installed"):
                sm_none.train()

    def test_retraining_persistence_and_validation_errors(self):
        xt = np.linspace(0.0, 3.0, 8).reshape(-1, 1)
        yt = np.sin(xt)
        xq = np.array([[0.5], [1.5], [2.5]])

        sm = PFN(estimator=_MockTabICLRegressor(), print_global=False)
        # Untrained calls raise RuntimeError
        with self.assertRaises(RuntimeError):
            sm.predict_quantiles(xq)
        with self.assertRaises(RuntimeError):
            sm.predict_ei(xq)

        sm.set_training_values(xt, yt)
        sm.train()
        y1 = sm.predict_values(xq)

        # Sequential retraining with new observations updates predictions
        xt2 = np.vstack([xt, [[1.5]]])
        yt2 = np.vstack([yt, [[10.0]]])
        sm.set_training_values(xt2, yt2)
        sm.train()
        y2 = sm.predict_values(xq)
        self.assertGreater(float(y2[1, 0]), float(y1[1, 0]) + 1.0)

        # Derivatives not supported
        with self.assertRaises(NotImplementedError):
            sm.predict_derivatives(xq, 0)

        # Invalid option / argument checks
        with self.assertRaises(ValueError):
            sm.predict_quantiles(xq, alphas=[0.0, 0.5])
        with self.assertRaises(ValueError):
            sm.predict_quantiles(xq, alphas=[0.5, 1.0])
        with self.assertRaises(ValueError):
            sm.predict_ei(xq, f_min=np.nan)
        with self.assertRaises(ValueError):
            sm.predict_ei(xq, f_min=[0.0, 1.0])

        sm_bad = PFN(backend="custom", print_global=False)
        sm_bad.set_training_values(xt, yt)
        with self.assertRaises(ValueError):
            sm_bad.train()

        sm_bad_nq = PFN(
            estimator=_MockTabICLRegressor(), n_quantiles=2, print_global=False
        )
        sm_bad_nq.set_training_values(xt, yt)
        with self.assertRaises(ValueError):
            sm_bad_nq.train()

        sm_point = PFN(estimator=_PointOnlyRegressor(), print_global=False)
        sm_point.set_training_values(xt, yt)
        sm_point.train()
        with self.assertRaises(RuntimeError):
            sm_point.predict_variances(xq)

        # Pickle & save/load roundtrip
        sm_pkl = pickle.loads(pickle.dumps(sm))
        np.testing.assert_allclose(sm_pkl.predict_values(xq), y2, atol=1e-12)
        np.testing.assert_allclose(
            sm_pkl.predict_variances(xq), sm.predict_variances(xq), atol=1e-12
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "pfn_model.pkl")
            sm.save(path)
            sm_loaded = PFN.load(path)
            np.testing.assert_allclose(sm_loaded.predict_values(xq), y2, atol=1e-12)

    def test_ego_integration_continuous_and_mixed_space(self):
        # 1. Continuous 1D EGO with PFN (exact non-Gaussian EI)
        def fun_1d(x):
            x = np.atleast_2d(x)
            return ((x[:, 0] - 1.5) ** 2).reshape(-1, 1)

        surr_cont = PFN(
            xlimits=np.array([[0.0, 3.0]]),
            estimator=_MockTabDPTRegressor(),
            print_global=False,
        )
        ego_cont = EGO(
            n_iter=3,
            n_doe=5,
            n_start=4,
            criterion="EI",
            surrogate=surr_cont,
            seed=42,
        )
        x_opt, y_opt, _, x_data, y_data = ego_cont.optimize(fun=fun_1d)
        self.assertEqual(x_data.shape, (8, 1))
        self.assertEqual(y_data.shape, (8, 1))
        self.assertTrue(np.isfinite(float(np.asarray(y_opt).ravel()[0])))
        self.assertEqual(np.asarray(x_opt).size, 1)

        # 2. Mixed-variable (continuous + ordinal + categorical) EGO with PFN
        ds_mix = DesignSpace(
            [
                FloatVariable(0.0, 4.0),
                OrdinalVariable([0.5, 1.0, 2.0]),
                CategoricalVariable(["matA", "matB", "matC"]),
            ]
        )

        def fun_mix(x):
            x = np.atleast_2d(x)
            cat_offset = np.where(x[:, 2] == 1, -1.0, np.where(x[:, 2] == 2, 0.5, 0.0))
            return ((x[:, 0] - 2.0) ** 2 + 0.3 * x[:, 1] + cat_offset).reshape(-1, 1)

        surr_mix = PFN(
            design_space=ds_mix,
            estimator=_MockTabICLRegressor(),
            print_global=False,
        )
        ego_mix = EGO(
            n_iter=2,
            n_doe=6,
            n_start=4,
            criterion="EI",
            surrogate=surr_mix,
            seed=42,
        )
        x_opt_m, y_opt_m, _, x_data_m, y_data_m = ego_mix.optimize(fun=fun_mix)
        self.assertEqual(x_data_m.shape, (8, 3))
        self.assertEqual(y_data_m.shape, (8, 1))
        self.assertTrue(np.isfinite(float(np.asarray(y_opt_m).ravel()[0])))
        self.assertEqual(np.asarray(x_opt_m).size, 3)

    @unittest.skipIf(not TABICL_AVAILABLE, "tabicl not installed")
    def test_live_tabicl_smoke(self):
        rng = np.random.default_rng(0)
        xt = rng.uniform(0.0, 1.0, size=(20, 2))
        yt = (np.sin(3.0 * xt[:, 0]) + xt[:, 1] ** 2).reshape(-1, 1)
        xq = rng.uniform(0.0, 1.0, size=(5, 2))

        sm = PFN(backend="tabicl", print_global=False)
        sm.set_training_values(xt, yt)
        sm.train()
        self.assertEqual(sm.predict_values(xq).shape, (5, 1))
        self.assertEqual(sm.predict_variances(xq).shape, (5, 1))
        self.assertEqual(sm.predict_quantiles(xq, alphas=[0.1, 0.5, 0.9]).shape, (5, 3))
        self.assertEqual(sm.predict_ei(xq).shape, (5, 1))


if __name__ == "__main__":
    unittest.main()
