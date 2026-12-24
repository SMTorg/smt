"""Tests of the PFN (pretrained tabular foundation model) surrogate wrapper."""

import os
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    _quantiles_to_ei,
    _quantiles_to_variance,
)
from smt.utils.sm_test_case import SMTestCase

RUN_LIVE_TESTS = TABICL_AVAILABLE and os.environ.get("RUN_SLOW_TESTS") == "1"


def gaussian_ei(mean, std, f_min):
    z = (f_min - mean) / std
    return (f_min - mean) * norm.cdf(z) + std * norm.pdf(z)


class MockTabICLRegressor:
    """Gaussian predictions through the interface of tabicl.TabICLRegressor."""

    def __init__(
        self,
        n_estimators=8,
        random_state=42,
        device=None,
        model_path=None,
        kv_cache=False,
    ):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.device = device
        self.model_path = model_path

    def fit(self, X, y):
        self.X_fit = X
        self.x = np.asarray(X, dtype=float)
        self.y = y
        return self

    def mean_std(self, X):
        dist = np.linalg.norm(np.asarray(X, dtype=float)[:, None] - self.x, axis=2)
        w = np.exp(-0.5 * dist**2) + 1e-12
        return w @ self.y / w.sum(axis=1), 0.05 + 0.2 * dist.min(axis=1)

    def predict(self, X, output_type="mean", alphas=None):
        self.X_predict = X
        mean, std = self.mean_std(X)
        results = {}
        if output_type == "mean":
            results["mean"] = mean
        if output_type == "quantiles":
            results["quantiles"] = mean[:, None] + np.outer(std, norm.ppf(alphas))
        # tabicl raises KeyError for unknown types, such as "full"
        return results[output_type]


class PointRegressor:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


def make_mock():
    return MockTabICLRegressor()


def trained(xt, yt, **options):
    options.setdefault("estimator", MockTabICLRegressor())
    sm = PFN(print_global=False, **options)
    sm.set_training_values(xt, yt)
    sm.train()
    return sm


class TestPFN(SMTestCase):
    def setUp(self):
        self.xt = np.random.default_rng(0).uniform(0.0, 2.0, (15, 2))
        self.yt = np.sin(self.xt[:, :1]) + 0.5 * self.xt[:, 1:]
        self.xq = np.random.default_rng(1).uniform(0.0, 2.0, (6, 2))

    def test_gaussian_quantiles_give_exact_variance_and_ei(self):
        mean, std = np.array([1.2, -3.0, 1e7]), np.array([0.6, 2.0, 0.5])
        for z in (np.linspace(-4, 4, 99), np.array([-1.0, 0.3, 0.5])):
            q = mean[:, None] + np.outer(std, z)
            np.testing.assert_allclose(
                _quantiles_to_variance(q, norm.cdf(z)), std**2, rtol=1e-6
            )
            # Including f_min far outside of the range of the quantiles
            for n_std in (-7.0, -4.5, -1.0, 0.0, 2.0, 6.0):
                for k in range(2):
                    f_min = mean[k] + n_std * std[k]
                    ei = _quantiles_to_ei(q[k : k + 1], norm.cdf(z), f_min)
                    self.assertGreater(ei[0], 0.0)
                    np.testing.assert_allclose(
                        ei, gaussian_ei(mean[k], std[k], f_min), rtol=1e-6
                    )

    def test_non_gaussian_and_degenerate_quantiles(self):
        # Uniform distribution on [0, 1]
        alphas = norm.cdf(np.linspace(-4, 4, 199))
        q = alphas[None, :]
        np.testing.assert_allclose(_quantiles_to_variance(q, alphas), 1 / 12, rtol=1e-3)
        for f_min in (0.1, 0.5, 0.9):
            np.testing.assert_allclose(
                _quantiles_to_ei(q, alphas, f_min), f_min**2 / 2, rtol=2e-3
            )
        # All the mass on one value, below, at and above f_min
        q = np.full((1, 199), 2.0)
        np.testing.assert_allclose(_quantiles_to_variance(q, alphas), 0.0, atol=1e-12)
        for f_min, ei in ((1.0, 0.0), (2.0, 0.0), (5.0, 3.0)):
            np.testing.assert_allclose(
                _quantiles_to_ei(q, alphas, f_min), ei, atol=1e-12
            )

    def test_estimator_interfaces(self):
        gp = GaussianProcessRegressor(RBF(), alpha=1e-3, optimizer=None)
        yt2 = np.hstack([self.yt, -2 * self.yt])
        for estimator in (
            MockTabICLRegressor(),
            gp,
            make_pipeline(StandardScaler(), gp),
            MockTabICLRegressor,
            make_mock,
        ):
            with self.subTest(estimator=estimator):
                sm = trained(self.xt, self.yt, estimator=estimator)
                mean = sm.predict_values(self.xq)
                var = sm.predict_variances(self.xq)
                q = sm.predict_quantiles(self.xq)
                self.assertEqual(mean.shape, (6, 1))
                self.assertEqual(q.shape, (6, 3))
                np.testing.assert_allclose(q[:, 1:2], mean, atol=1e-8)
                np.testing.assert_allclose(
                    q[:, 2:], mean + np.sqrt(var) * norm.ppf(0.9), atol=1e-8
                )
                np.testing.assert_allclose(
                    sm.predict_ei(self.xq),
                    gaussian_ei(mean, np.sqrt(var), self.yt.min()),
                    atol=1e-8,
                )

                sm = trained(self.xt, yt2, estimator=estimator)
                mean = sm.predict_values(self.xq)
                std = np.sqrt(sm.predict_variances(self.xq))
                self.assertEqual(mean.shape, (6, 2))
                self.assertEqual(std.shape, (6, 2))
                np.testing.assert_array_equal(sm.predict_quantiles(self.xq)[:, :, 0], q)
                ei = sm.predict_ei(self.xq, f_min=[0.1, -0.5])
                for j, f_min in enumerate([0.1, -0.5]):
                    np.testing.assert_allclose(
                        ei[:, j], gaussian_ei(mean[:, j], std[:, j], f_min), atol=1e-8
                    )

    def test_quantiles_order_and_crossing(self):
        class Crossing(MockTabICLRegressor):
            def predict(self, X, output_type="mean", alphas=None):
                return super().predict(X, output_type, alphas)[:, ::-1]

        sm = trained(self.xt, self.yt)
        expected = sm.predict_quantiles(self.xq, [0.1, 0.5, 0.9])
        np.testing.assert_array_equal(
            sm.predict_quantiles(self.xq, [0.9, 0.1, 0.5, 0.9]),
            expected[:, [2, 0, 1, 2]],
        )
        sm = trained(self.xt, self.yt, estimator=Crossing())
        np.testing.assert_array_equal(
            sm.predict_quantiles(self.xq, [0.1, 0.5, 0.9]), expected
        )

    def test_mixed_design_space(self):
        ds = DesignSpace(
            [
                FloatVariable(0.0, 10.0),
                IntegerVariable(1, 5),
                OrdinalVariable([0.0625, 0.125, 0.25, 0.5]),
                OrdinalVariable(["low", "medium", "high"]),
                # Labels which are the same as strings
                CategoricalVariable(["1", 1, "steel"]),
            ]
        )
        # The last categorical level is missing
        xt = np.array(
            [[1.0, 2, 0, 0, 0], [3.5, 4, 1, 1, 1], [6.0, 1, 2, 2, 0], [8.5, 5, 3, 0, 1]]
        )
        # Relaxed values, as given by a continuous optimizer
        xq = np.array([[4.0, 2.9, 2.1, 1.9, 1.9], [12.0, 1.1, 0.2, 0.1, 0.1]])
        expected = [[4.0, 3, 0.25, 2, 2], [12.0, 1, 0.0625, 0, 0]]
        for pandas_available in {PANDAS_AVAILABLE, False}:
            with mock.patch(
                "smt.surrogate_models.pfn.PANDAS_AVAILABLE", pandas_available
            ):
                sm = trained(xt, xt[:, 0], design_space=ds)
                xq_before = xq.copy()
                sm.predict_values(xq)
            np.testing.assert_array_equal(xq, xq_before)
            model = sm._models[0]
            np.testing.assert_array_equal(np.asarray(model.X_predict), expected)
            np.testing.assert_array_equal(
                np.asarray(model.X_fit)[:, 2], [0.0625, 0.125, 0.25, 0.5]
            )
            if pandas_available:
                dtypes = [str(t) for t in model.X_predict.dtypes]
                self.assertEqual(dtypes, ["float64"] * 4 + ["category"])
                self.assertEqual(list(model.X_predict["x4"].cat.categories), [0, 1, 2])
            else:
                self.assertIsInstance(model.X_predict, np.ndarray)

        with self.assertRaises(ValueError):
            trained(self.xt, self.yt, design_space=ds)

    def test_hierarchical_design_space(self):
        ds = DesignSpace(
            [
                CategoricalVariable(["A", "B"]),
                FloatVariable(0.0, 1.0),
            ]
        )
        ds.declare_decreed_var(decreed_var=1, meta_var=0, meta_value="A")
        sm = trained(
            np.array([[0, 0.1], [0, 0.9], [1, 0.3], [1, 0.8]]),
            np.arange(4.0),
            design_space=ds,
        )
        # The second variable has no effect when it is not acting
        y = sm.predict_values(np.array([[1, 0.0], [1, 1.0], [0, 0.0], [0, 1.0]]))
        self.assertEqual(y[0], y[1])
        self.assertNotEqual(y[2], y[3])

    def test_categorical_features_without_design_space(self):
        xt = np.array([[0.0, 1], [1.0, 3], [2.0, 3], [3.0, 1]])
        for features in ([1], np.array([1])):
            sm = trained(xt, xt[:, 0], categorical_features=features)
            sm.predict_values(xt)
            x = sm._models[0].X_predict
            np.testing.assert_array_equal(np.asarray(x, dtype=float), xt)
            if PANDAS_AVAILABLE:
                self.assertEqual(list(x["x1"].cat.categories), [1, 3])
        with self.assertRaises(ValueError):
            trained(xt, xt[:, 0], categorical_features=[2])

    def test_tabicl_construction(self):
        module = types.SimpleNamespace(TabICLRegressor=MockTabICLRegressor)
        with (
            mock.patch.dict(sys.modules, tabicl=module),
            mock.patch("smt.surrogate_models.pfn.TABICL_AVAILABLE", True),
        ):
            sm = trained(self.xt, self.yt, estimator=None)
            model = sm._models[0]
            self.assertEqual((model.device, model.random_state), (None, 42))

            sm = trained(
                self.xt,
                self.yt,
                estimator=None,
                device="cpu",
                checkpoint_path="weights.ckpt",
                seed=1,
                estimator_kwargs={"n_estimators": 4},
            )
            model = sm._models[0]
            self.assertEqual(
                (
                    model.device,
                    model.model_path,
                    model.random_state,
                    model.n_estimators,
                ),
                ("cpu", "weights.ckpt", 1, 4),
            )

        with mock.patch("smt.surrogate_models.pfn.TABICL_AVAILABLE", False):
            with self.assertRaisesRegex(RuntimeError, "TabICL is not installed"):
                trained(self.xt, self.yt, estimator=None)

    def test_import_is_lazy(self):
        code = "import sys, smt.surrogate_models.pfn; print('tabicl' in sys.modules)"
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(out.stdout.strip(), "False")

    def test_invalid_uses(self):
        sm = PFN(estimator=MockTabICLRegressor(), print_global=False)
        with self.assertRaises(RuntimeError):
            sm.predict_quantiles(self.xq)
        with self.assertRaises(RuntimeError):
            sm.predict_ei(self.xq)

        sm = trained(self.xt, self.yt)
        for alphas in ([0.0, 0.5], [1.0], [np.nan], []):
            with self.assertRaises(ValueError):
                sm.predict_quantiles(self.xq, alphas)
        for f_min in (np.nan, [0.0, 1.0]):
            with self.assertRaises(ValueError):
                sm.predict_ei(self.xq, f_min)
        with self.assertRaises(NotImplementedError):
            sm.predict_derivatives(self.xq, 0)
        with self.assertRaises(ValueError):
            trained(self.xt, self.yt, n_quantiles=2)

        class MeanOnly(MockTabICLRegressor):
            """Ignores output_type, like the default mode of TabLDMRegressor."""

            def predict(self, X, output_type="mean", alphas=None):
                return super().predict(X)

        sm = trained(self.xt, self.yt, estimator=MeanOnly())
        with self.assertRaisesRegex(RuntimeError, "requested quantiles"):
            sm.predict_ei(self.xq)

        sm = trained(self.xt, self.yt, estimator=PointRegressor())
        self.assertEqual(sm.predict_values(self.xq).shape, (6, 1))
        for predict in (sm.predict_variances, sm.predict_quantiles, sm.predict_ei):
            with self.assertRaises(RuntimeError):
                predict(self.xq)

    def test_retraining_and_persistence(self):
        sm = trained(self.xt, self.yt, estimator=make_mock)
        y1 = sm.predict_values(self.xq)
        sm.set_training_values(self.xt, self.yt + 1.0)
        sm.train()
        y2 = sm.predict_values(self.xq)
        np.testing.assert_allclose(y2, y1 + 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "pfn")
            sm.save(path)
            loaded = PFN.load(path)
        for sm2 in (loaded, pickle.loads(pickle.dumps(sm))):
            np.testing.assert_array_equal(sm2.predict_values(self.xq), y2)
            np.testing.assert_array_equal(
                sm2.predict_ei(self.xq), sm.predict_ei(self.xq)
            )

    def test_ego_mixed(self):
        ds = DesignSpace(
            [
                FloatVariable(0.0, 4.0),
                OrdinalVariable([0.5, 1.0, 2.0]),
                CategoricalVariable(["A", "B", "C"]),
            ]
        )

        def fun(x):
            offset = np.array([0.0, -1.0, 0.5])[x[:, 2].astype(int)]
            return ((x[:, 0] - 2.0) ** 2 + 0.3 * x[:, 1] + offset).reshape(-1, 1)

        ego = EGO(
            n_iter=2,
            n_doe=6,
            n_start=4,
            criterion="EI",
            surrogate=PFN(
                design_space=ds, estimator=MockTabICLRegressor(), print_global=False
            ),
            seed=42,
        )
        _, y_opt, _, x_data, y_data = ego.optimize(fun=fun)
        self.assertEqual(x_data.shape, (8, 3))
        self.assertEqual(y_opt, y_data.min())

    @unittest.skipIf(not RUN_LIVE_TESTS, "tabicl not installed or RUN_SLOW_TESTS != 1")
    def test_tabicl_continuous(self):
        sm = trained(self.xt, self.yt, estimator=None)
        model = sm._models[0]
        y = np.sin(self.xq[:, :1]) + 0.5 * self.xq[:, 1:]
        error = sm.predict_values(self.xq) - y
        self.assertLess(np.sqrt(np.mean(error**2)), 0.5 * y.std())
        native = model.predict(self.xq, output_type="variance")
        np.testing.assert_allclose(
            sm.predict_variances(self.xq)[:, 0], native, rtol=0.2
        )
        self.assertEqual(sm.predict_quantiles(self.xq).shape, (6, 3))
        # Compared with the 999 quantiles predicted by the model
        raw = model.predict(self.xq, output_type="raw_quantiles")
        f_min = np.median(y)
        np.testing.assert_allclose(
            sm.predict_ei(self.xq, f_min)[:, 0],
            np.maximum(f_min - raw, 0.0).mean(axis=1),
            rtol=0.05,
            atol=2e-3,
        )
        self.assertTrue(np.all(sm.predict_ei(self.xq, self.yt.min() - 1.0) > 0.0))

    @unittest.skipIf(not RUN_LIVE_TESTS, "tabicl not installed or RUN_SLOW_TESTS != 1")
    def test_tabicl_mixed(self):
        ds = DesignSpace(
            [
                FloatVariable(0.0, 5.0),
                IntegerVariable(1, 4),
                OrdinalVariable([0.1, 0.5, 2.0]),
                CategoricalVariable(["steel", "aluminum", "titanium"]),
            ],
            seed=0,
        )

        def fun(x):
            return 0.3 * (x[:, 0] - 2) ** 2 + np.array([3.0, 0, 1])[x[:, 3].astype(int)]

        xt, _ = ds.sample_valid_x(40)
        xq, _ = ds.sample_valid_x(20)
        sm = trained(xt, fun(xt), estimator=None, design_space=ds)
        y = sm.predict_values(xq)
        self.assertLess(np.sqrt(np.mean((y[:, 0] - fun(xq)) ** 2)), 0.5 * fun(xq).std())
        self.assertTrue(np.all(sm.predict_variances(xq) > 0.0))
        self.assertTrue(np.all(sm.predict_ei(xq) > 0.0))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "pfn")
            sm.save(path)
            np.testing.assert_allclose(PFN.load(path).predict_values(xq), y, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
