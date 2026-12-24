"""
Prior-Data Fitted Network (PFN) surrogate: a thin wrapper, in the spirit of GPX,
around a pretrained tabular foundation model used for in-context regression.

This package is distributed under New BSD license.
"""

import copy
import inspect
from importlib.util import find_spec
from numbers import Integral

import numpy as np
from scipy.stats import norm

from smt.design_space import BaseDesignSpace, OrdinalVariable, ensure_design_space
from smt.surrogate_models.surrogate_model import SurrogateModel
from smt.utils import persistence

# Only looked up here: importing them is slow and is deferred until they are needed
TABICL_AVAILABLE = find_spec("tabicl") is not None
PANDAS_AVAILABLE = find_spec("pandas") is not None

# Outermost normal score of the quantile grid used for variances and EI
_Z_MAX = 4.0


def _segments(q, alphas):
    """Interpolate quantiles ``q`` (n, K) linearly in the normal score z = ppf(alpha).

    Returns the intercepts and slopes (n, K-1) of the quantile function
    ``m + s * z`` on each segment, and the K segment edges. The outer segments
    extend to infinity (Gaussian tails), so that a Gaussian is represented exactly.
    """
    z = norm.ppf(alphas)
    s = np.diff(q, axis=1) / np.diff(z)
    m = q[:, :-1] - s * z[:-1]
    return m, s, np.concatenate([[-np.inf], z[1:-1], [np.inf]])


def _quantiles_to_variance(q, alphas):
    """Variance of the distributions with increasing quantiles ``q`` (n, K)."""
    m, s, z = _segments(q, alphas)
    pdf = norm.pdf(z)
    # Integrals over each segment of the normal density times 1, z and z^2
    i0 = np.diff(norm.cdf(z))
    i1 = -np.diff(pdf)
    i2 = i0 - np.diff(np.where(np.isinf(z), 0.0, z) * pdf)
    d = m - np.sum(m * i0 + s * i1, axis=1, keepdims=True)
    return np.sum(d**2 * i0 + 2 * d * s * i1 + s**2 * i2, axis=1)


def _quantiles_to_ei(q, alphas, f_min):
    """``E[max(f_min - Y, 0)]`` for the distributions with increasing quantiles ``q``."""
    m, s, z = _segments(q, alphas)
    gain = f_min - m
    # Normal score at which the quantile function reaches f_min, in each segment
    root = np.where(gain > 0, np.inf, -np.inf)
    np.divide(gain, s, out=root, where=s > 0)
    top = np.clip(root, z[:-1], z[1:])
    ei = gain * (norm.cdf(top) - norm.cdf(z[:-1])) + s * (
        norm.pdf(top) - norm.pdf(z[:-1])
    )
    return np.maximum(np.sum(ei, axis=1), 0.0)


class PFN(SurrogateModel):
    """Pretrained tabular foundation model used as a surrogate.

    The built-in model is TabICLv2 (BSD-3-Clause code and weights, installed with
    ``pip install "smt[pfn]"``), whose weights are downloaded on first use. Any other
    regressor can be used with the ``estimator`` option. It needs ``fit(X, y)`` and
    ``predict(X)`` and, for variances, quantiles and expected improvement, either
    ``predict(X, output_type="quantiles", alphas=[...])`` as in TabICL, or
    ``predict(X, return_std=True)`` as in scikit-learn (Gaussian predictions).

    Categorical variables are given as integer codes, in pandas categorical columns when
    pandas is installed. How they are used depends on the model: TabICL encodes them as
    ordered integers.
    """

    name = "PFN"

    def _initialize(self):
        super()._initialize()
        declare = self.options.declare

        declare(
            "estimator",
            None,
            desc="Regressor, or function without argument returning one, "
            "used instead of the built-in model",
        )
        declare(
            "estimator_kwargs",
            None,
            types=(type(None), dict),
            desc="Extra arguments of TabICLRegressor. {'kv_cache': True} speeds up repeated "
            "predictions of a few points, but uses more memory and makes saved files much larger",
        )
        declare(
            "device",
            "auto",
            types=str,
            desc="Compute device of the built-in model ('auto', 'cpu', 'cuda', 'mps')",
        )
        declare(
            "checkpoint_path",
            None,
            types=(type(None), str),
            desc="Local path of the built-in model weights, for offline use",
        )
        declare(
            "seed",
            42,
            types=(type(None), Integral),
            desc="Random seed of the built-in model",
        )
        declare(
            "n_quantiles",
            99,
            types=Integral,
            desc="Number of quantiles used to compute variances and expected improvement",
        )
        declare(
            "categorical_features",
            None,
            types=(type(None), list, tuple, np.ndarray),
            desc="Indices of integer-coded categorical inputs when no design_space is given",
        )
        declare(
            "xlimits",
            None,
            types=(type(None), list, np.ndarray),
            desc="definition of a design space of float (continuous) variables: "
            "array-like of size nx x 2 (lower, upper bounds)",
        )
        declare(
            "design_space",
            None,
            types=(type(None), BaseDesignSpace, list, np.ndarray),
            desc="definition of the (hierarchical) design space: "
            "use `smt.design_space.DesignSpace` as the main API. Also accepts list of float variable bounds",
        )

        self.supports["variances"] = True

        self._models = []

    @property
    def design_space(self) -> BaseDesignSpace:
        xt = self.training_points.get(None)
        if xt is not None:
            xt = xt[0][0]

        ds = self.options["design_space"]
        if not isinstance(ds, BaseDesignSpace):
            xlimits = self.options["xlimits"] if ds is None else ds
            self.options["design_space"] = ensure_design_space(xt=xt, xlimits=xlimits)
        return self.options["design_space"]

    def _setup_variables(self, xt):
        """Find the variables to project, map to their values, or flag as categorical."""
        self._mixed_space = None
        self._ordinal_values = {}
        self._cat_levels = {}

        ds = self.options["design_space"]
        if isinstance(ds, BaseDesignSpace) and not ds.is_all_cont:
            if ds.n_dv != xt.shape[1]:
                raise ValueError(
                    f"design_space has {ds.n_dv} variables but xt has {xt.shape[1]} columns"
                )
            self._mixed_space = ds
            for i, var in enumerate(ds.design_variables):
                if ds.is_cat_mask[i]:
                    self._cat_levels[i] = np.arange(var.n_values)
                elif isinstance(var, OrdinalVariable):
                    try:
                        self._ordinal_values[i] = np.array(
                            [float(v) for v in var.values]
                        )
                    except ValueError:
                        pass  # not numeric: keep the ranks

        features = self.options["categorical_features"]
        for i in [] if features is None else map(int, features):
            if not 0 <= i < xt.shape[1]:
                raise ValueError(f"categorical_features index {i} is out of bounds")
            self._cat_levels.setdefault(i, np.unique(np.rint(xt[:, i])).astype(int))

    def _prepare_inputs(self, x):
        """Convert SMT inputs (n, nx) to what is passed to the regressor."""
        x = np.array(x, dtype=float)
        if self._mixed_space is not None:
            # Project on valid levels and impute the inactive variables
            x, _ = self._mixed_space.correct_get_acting(x)
        for i, values in self._ordinal_values.items():
            x[:, i] = values[x[:, i].astype(int)]
        for i in self._cat_levels:
            x[:, i] = np.rint(x[:, i])

        if not (self._cat_levels and PANDAS_AVAILABLE):
            return x

        import pandas as pd

        df = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
        for i, levels in self._cat_levels.items():
            df[f"x{i}"] = pd.Categorical(x[:, i].astype(int), categories=levels)
        return df

    def _build_estimator(self):
        estimator = self.options["estimator"]
        if estimator is not None:
            if isinstance(estimator, type) or not hasattr(estimator, "fit"):
                return estimator()
            return copy.deepcopy(estimator)

        if not TABICL_AVAILABLE:
            raise RuntimeError(
                'TabICL is not installed. Install it with: pip install "smt[pfn]", '
                "or give another regressor with the estimator option"
            )
        from tabicl import TabICLRegressor

        device = self.options["device"]
        kwargs = {
            "device": None if device == "auto" else device,
            "model_path": self.options["checkpoint_path"],
            "random_state": self.options["seed"],
            **(self.options["estimator_kwargs"] or {}),
        }
        return TabICLRegressor(**kwargs)

    def _train(self):
        if self.options["n_quantiles"] < 3:
            raise ValueError("n_quantiles must be at least 3")
        xt, yt = self.training_points[None][0]
        self._setup_variables(xt)
        x = self._prepare_inputs(xt)
        # One regressor per output
        self._models = []
        for y in yt.T:
            model = self._build_estimator()
            model.fit(x, y)
            self._models.append(model)

    def _predict_outputs(self, x, func):
        """Stack ``func(model, inputs, output index)`` over the outputs (last axis)."""
        x = self._prepare_inputs(x)
        return np.stack(
            [func(model, x, j) for j, model in enumerate(self._models)], axis=-1
        )

    @staticmethod
    def _model_quantiles(model, x, alphas):
        """Quantiles (n, K) at the increasing levels ``alphas``, without crossing."""
        params = inspect.signature(model.predict).parameters
        if "alphas" in params:
            q = model.predict(x, output_type="quantiles", alphas=alphas.tolist())
            if np.shape(q) != (len(x), len(alphas)):
                raise RuntimeError(
                    f"{type(model).__name__} did not return the requested quantiles"
                )
            return np.sort(np.asarray(q, dtype=float), axis=1)

        # A scikit-learn Pipeline forwards its keyword arguments to the final step
        if "return_std" in params or any(
            p.kind is p.VAR_KEYWORD for p in params.values()
        ):
            mean, std = model.predict(x, return_std=True)
            return np.reshape(mean, (-1, 1)) + np.outer(std, norm.ppf(alphas))

        raise RuntimeError(
            f"{type(model).__name__} provides neither quantiles nor standard deviations"
        )

    def _check_trained(self):
        if not self._models:
            raise RuntimeError("PFN must be trained first")

    def _quantile_grid(self):
        return norm.cdf(np.linspace(-_Z_MAX, _Z_MAX, self.options["n_quantiles"]))

    def _predict_values(self, x):
        return self._predict_outputs(
            x, lambda model, x, _: np.asarray(model.predict(x), dtype=float).ravel()
        )

    def _predict_variances(self, x):
        alphas = self._quantile_grid()
        return self._predict_outputs(
            x,
            lambda model, x, _: _quantiles_to_variance(
                self._model_quantiles(model, x, alphas), alphas
            ),
        )

    def _predict_posterior(self, x, func):
        """Same as ``predict_values`` for the quantities specific to PFN."""
        x = self._pre_predict(x)
        with self.printer._timed_context("Predicting", key="prediction"):
            y = self._predict_outputs(x, func)
        return self._post_predict(x, y)

    def predict_quantiles(self, x, alphas=(0.1, 0.5, 0.9)):
        """
        Predict quantiles of the output distribution.

        Parameters
        ----------
        x : np.ndarray[nt, nx] or np.ndarray[nt]
            Input values for the prediction points.
        alphas : sequence of float
            Quantile levels, strictly between 0 and 1, in any order.

        Returns
        -------
        np.ndarray[nt, len(alphas)] or np.ndarray[nt, len(alphas), ny] if ny > 1
            Quantiles in the order of ``alphas``.
        """
        self._check_trained()
        alphas = np.atleast_1d(np.asarray(alphas, dtype=float))
        if alphas.size == 0 or not np.all((alphas > 0) & (alphas < 1)):
            raise ValueError(f"alphas must be strictly between 0 and 1, got {alphas}")
        levels, order = np.unique(alphas, return_inverse=True)
        q = self._predict_posterior(
            x, lambda model, x, _: self._model_quantiles(model, x, levels)[:, order]
        )
        return q[:, :, 0] if q.shape[2] == 1 else q

    def predict_ei(self, x, f_min=None):
        """
        Expected improvement ``E[max(f_min - Y(x), 0)]``, for minimization.

        It is computed from the predicted quantiles, without assuming that the
        predicted distribution is Gaussian.

        Parameters
        ----------
        x : np.ndarray[nt, nx] or np.ndarray[nt]
            Input values for the prediction points.
        f_min : float or np.ndarray[ny], optional
            Best known value of each output. Default is the training minimum.

        Returns
        -------
        np.ndarray[nt, ny]
            Expected improvement at the prediction points.
        """
        self._check_trained()
        if f_min is None:
            f_min = np.min(self.training_points[None][0][1], axis=0)
        f_min = np.broadcast_to(np.asarray(f_min, dtype=float).ravel(), self.ny)
        if not np.all(np.isfinite(f_min)):
            raise ValueError(f"f_min must be finite, got {f_min}")
        alphas = self._quantile_grid()
        return self._predict_posterior(
            x,
            lambda model, x, j: _quantiles_to_ei(
                self._model_quantiles(model, x, alphas), alphas, f_min[j]
            ),
        )

    def save(self, filename):
        """Save the trained model. A function given as estimator must be picklable."""
        persistence.save(self, filename)

    @staticmethod
    def load(filename):
        """Load a model saved with ``save``."""
        return persistence.load(filename)
