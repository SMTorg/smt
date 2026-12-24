"""
Prior-Data Fitted Network (PFN) / Tabular Foundation Model surrogate wrapper.

Provides a vendor-neutral SMT ``SurrogateModel`` interface over open-source /
open-weights in-context tabular regression models with native mixed-variable
(continuous, integer, ordinal, categorical) and probabilistic uncertainty
support:

- ``"tabicl"`` (default): TabICLv2 (Inria SODA, BSD-3-Clause code & weights).
- ``"tabdpt"``: TabDPT 1.3 (Layer 6 AI, Apache-2.0 inference & weights).
- ``"mitra"``: Mitra-v2 (Amazon / AutoGluon, Apache-2.0 code & weights).
- ``"tabpfn"``: TabPFN (Prior Labs; Apache-2.0 code; v2 weights under Prior Labs
  modified Apache-2.0 + attribution; v2.5/v3+ weights are non-commercial).
- ``"custom"``: Any user-supplied scikit-learn / PFN probabilistic regressor
  instance or zero-argument factory passed via ``estimator=...``.

This package is distributed under New BSD license.
"""

from __future__ import annotations

import copy
import inspect
import warnings
from numbers import Integral

import numpy as np
from scipy.stats import norm

from smt.design_space import (
    BaseDesignSpace,
    CategoricalVariable,
    FloatVariable,
    IntegerVariable,
    OrdinalVariable,
    ensure_design_space,
)
from smt.surrogate_models.surrogate_model import SurrogateModel
from smt.utils import persistence

try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    pd = None
    PANDAS_AVAILABLE = False

try:
    from tabicl import TabICLRegressor

    TABICL_AVAILABLE = True
except ImportError:
    TabICLRegressor = None
    TABICL_AVAILABLE = False

try:
    from tabdpt import TabDPTRegressor

    TABDPT_AVAILABLE = True
except ImportError:
    TabDPTRegressor = None
    TABDPT_AVAILABLE = False

try:
    from mitra_finetune import MitraFinetune

    MITRA_AVAILABLE = True
except ImportError:
    MitraFinetune = None
    MITRA_AVAILABLE = False

try:
    from tabpfn import TabPFNRegressor

    TABPFN_AVAILABLE = True
except ImportError:
    TabPFNRegressor = None
    TABPFN_AVAILABLE = False

PFN_AVAILABLE = (
    TABICL_AVAILABLE or TABDPT_AVAILABLE or MITRA_AVAILABLE or TABPFN_AVAILABLE
)

_BACKEND_PRIORITY = ("tabicl", "tabdpt", "mitra", "tabpfn")
_BACKEND_INSTALL_HINTS = {
    "tabicl": 'pip install smt["pfn"]  # or: pip install tabicl>=2.0',
    "tabdpt": 'pip install smt["pfn-tabdpt"]  # or: pip install tabdpt>=1.3',
    "mitra": 'pip install smt["pfn-mitra"]  # or: pip install mitra-finetune>=0.3',
    "tabpfn": 'pip install smt["pfn-tabpfn"]  # or: pip install tabpfn>=2.0',
}


def _to_numpy(arr) -> np.ndarray:
    """Convert NumPy, PyTorch, or array-like values to a float64 NumPy array."""
    if hasattr(arr, "detach") and callable(arr.detach):
        arr = arr.detach()
    if hasattr(arr, "cpu") and callable(arr.cpu):
        arr = arr.cpu()
    if hasattr(arr, "numpy") and callable(arr.numpy):
        arr = arr.numpy()
    return np.asarray(arr, dtype=float)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax on 2D array ``(n, k)``."""
    z = np.atleast_2d(_to_numpy(logits))
    z_shift = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def _validate_bar_inputs(logits, borders):
    """Validate and broadcast bar-distribution ``logits`` and ``borders``."""
    probs = _softmax_rows(logits)
    edges = _to_numpy(borders)
    if edges.ndim == 1:
        edges = edges[None, :]
    if edges.ndim != 2 or edges.shape[1] != probs.shape[1] + 1:
        raise ValueError(
            f"Bar distribution borders shape {edges.shape} is incompatible with "
            f"logits shape {probs.shape} (expected num_bars + 1 edges)."
        )
    if edges.shape[0] not in (1, probs.shape[0]):
        raise ValueError(
            f"Bar distribution borders batch size ({edges.shape[0]}) must be 1 or "
            f"match logits batch size ({probs.shape[0]})."
        )
    widths = np.diff(edges, axis=1)
    if np.any(widths <= 0.0) or not np.all(np.isfinite(edges)):
        raise ValueError(
            "Bar distribution borders must be finite and strictly increasing."
        )
    return probs, edges, widths


def _bar_distribution_moments(logits, borders):
    """Exact mean and variance of a piecewise-uniform bar distribution.

    Uses the law of total variance across uniform histogram bins ``[a_k, b_k]``:
        ``Var(Y) = sum_k p_k * ((c_k - mu)^2 + w_k^2 / 12)``.

    Returns
    -------
    mean : np.ndarray of shape (n,)
    var : np.ndarray of shape (n,)
    """
    probs, edges, widths = _validate_bar_inputs(logits, borders)
    centers = 0.5 * (edges[:, :-1] + edges[:, 1:])
    mean = np.sum(probs * centers, axis=1)
    second_central = (centers - mean[:, None]) ** 2 + (widths**2) / 12.0
    var = np.maximum(np.sum(probs * second_central, axis=1), 0.0)
    return mean, var


def _bar_distribution_quantiles(logits, borders, alphas) -> np.ndarray:
    """Exact quantiles of a piecewise-uniform bar distribution.

    Returns an array of shape ``(n, len(alphas))``.
    """
    probs, edges, widths = _validate_bar_inputs(logits, borders)
    alpha_arr = np.asarray(alphas, dtype=float).ravel()
    n_pts = probs.shape[0]
    cdf = np.concatenate([np.zeros((n_pts, 1)), np.cumsum(probs, axis=1)], axis=1)
    cdf[:, -1] = 1.0

    out = np.empty((n_pts, alpha_arr.size), dtype=float)
    for i in range(n_pts):
        e_i = edges[0] if edges.shape[0] == 1 else edges[i]
        w_i = widths[0] if widths.shape[0] == 1 else widths[i]
        p_i = probs[i]
        c_i = cdf[i]
        idx = np.clip(np.searchsorted(c_i[1:], alpha_arr, side="left"), 0, p_i.size - 1)
        p_bin = p_i[idx]
        frac = np.where(
            p_bin > 0.0, (alpha_arr - c_i[idx]) / np.where(p_bin > 0.0, p_bin, 1.0), 0.0
        )
        frac = np.clip(frac, 0.0, 1.0)
        out[i] = e_i[idx] + frac * w_i[idx]
    return out


def _bar_distribution_ei(logits, borders, f_min: float) -> np.ndarray:
    """Exact minimization Expected Improvement ``E[max(f_min - Y, 0)]`` over bar bins.

    For each bin ``[a_k, b_k]`` with width ``w_k = b_k - a_k`` and center ``c_k``:
    - ``b_k <= f_min``: full bin contribution ``p_k * (f_min - c_k)``;
    - ``a_k < f_min < b_k``: partial triangle contribution ``p_k * (f_min - a_k)^2 / (2 * w_k)``;
    - ``a_k >= f_min``: ``0``.
    """
    probs, edges, widths = _validate_bar_inputs(logits, borders)
    a = edges[:, :-1]
    b = edges[:, 1:]
    centers = 0.5 * (a + b)

    full = b <= f_min
    partial = (a < f_min) & (f_min < b)
    contrib = np.zeros_like(probs)
    contrib = np.where(full, f_min - centers, contrib)
    contrib = np.where(partial, ((f_min - a) ** 2) / (2.0 * widths), contrib)
    return np.maximum(np.sum(probs * contrib, axis=1), 0.0)


def _quantiles_to_mean_variance(q_vals: np.ndarray, alphas: np.ndarray):
    """Approximate mean and variance from an ordered quantile grid ``(n, K)``.

    Uses trapezoidal integration over ``[0, 1]`` with flat endpoint extension on
    ``[0, alphas[0]]`` and ``[alphas[-1], 1]``.
    """
    q = np.atleast_2d(_to_numpy(q_vals))
    a = np.asarray(alphas, dtype=float).ravel()
    if q.shape[1] != a.size or a.size < 2:
        raise ValueError(
            f"Quantiles shape {q.shape} must match alphas length {a.size} (>= 2)."
        )
    # Pad endpoints 0 and 1 with boundary quantiles so weights sum exactly to 1
    a_ext = np.concatenate([[0.0], a, [1.0]])
    q_ext = np.concatenate([q[:, :1], q, q[:, -1:]], axis=1)
    da = np.diff(a_ext)
    mean = np.sum(0.5 * (q_ext[:, :-1] + q_ext[:, 1:]) * da[None, :], axis=1)
    sq_diff = (q_ext - mean[:, None]) ** 2
    var = np.maximum(
        np.sum(0.5 * (sq_diff[:, :-1] + sq_diff[:, 1:]) * da[None, :], axis=1), 0.0
    )
    return mean, var


def _quantiles_to_ei(
    q_vals: np.ndarray, alphas: np.ndarray, f_min: float
) -> np.ndarray:
    """Piecewise-linear Expected Improvement ``int_0^1 max(f_min - q(u), 0) du``.

    Computes exact area under each segment ``[u_k, u_{k+1}]``, including exact
    root interpolation when ``q(u)`` crosses ``f_min`` inside a segment.
    """
    q = np.atleast_2d(_to_numpy(q_vals))
    a = np.asarray(alphas, dtype=float).ravel()
    a_ext = np.concatenate([[0.0], a, [1.0]])
    q_ext = np.concatenate([q[:, :1], q, q[:, -1:]], axis=1)

    da = np.diff(a_ext)[None, :]  # (1, K+1)
    g0 = f_min - q_ext[:, :-1]  # improvement at left endpoint
    g1 = f_min - q_ext[:, 1:]  # improvement at right endpoint

    both_pos = (g0 >= 0.0) & (g1 >= 0.0)
    cross_down = (g0 > 0.0) & (g1 < 0.0)
    cross_up = (g0 < 0.0) & (g1 > 0.0)

    seg_area = np.zeros_like(g0)
    seg_area = np.where(both_pos, 0.5 * (g0 + g1) * da, seg_area)
    denom_down = np.where(cross_down, g0 - g1, 1.0)
    seg_area = np.where(cross_down, 0.5 * (g0**2 / denom_down) * da, seg_area)
    denom_up = np.where(cross_up, g1 - g0, 1.0)
    seg_area = np.where(cross_up, 0.5 * (g1**2 / denom_up) * da, seg_area)
    return np.maximum(np.sum(seg_area, axis=1), 0.0)


def _gaussian_ei(mean: np.ndarray, var: np.ndarray, f_min: float) -> np.ndarray:
    """Closed-form Gaussian Expected Improvement ``E[max(f_min - Y, 0)]``."""
    mu = np.asarray(mean, dtype=float).ravel()
    sig = np.sqrt(np.maximum(np.asarray(var, dtype=float).ravel(), 0.0))
    ei = np.zeros_like(mu)
    nz = sig > 1e-12
    if np.any(nz):
        z = (f_min - mu[nz]) / sig[nz]
        ei[nz] = (f_min - mu[nz]) * norm.cdf(z) + sig[nz] * norm.pdf(z)
    ei[~nz] = np.maximum(f_min - mu[~nz], 0.0)
    return np.maximum(ei, 0.0)


def _accepts_kwarg(fn, kwarg_name: str) -> bool:
    """Return True if callable ``fn`` accepts keyword argument ``kwarg_name``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


class PFN(SurrogateModel):
    """Prior-Data Fitted Network (PFN) / Tabular Foundation Model surrogate wrapper.

    Wraps open-source / open-weights in-context tabular regression models as a
    standard SMT ``SurrogateModel`` with mixed-variable ``DesignSpace`` routing,
    posterior predictive variance, arbitrary quantile predictions, and exact
    non-Gaussian Expected Improvement (``predict_ei``) for Bayesian optimization.

    Supported backends
    ------------------
    - ``"tabicl"`` (default under ``"auto"``): ``TabICLRegressor`` (TabICLv2,
      Inria SODA, **BSD-3-Clause** code and weights).
    - ``"tabdpt"``: ``TabDPTRegressor`` (TabDPT 1.3, Layer 6 AI, **Apache-2.0**
      inference code and weights, full ``BarDistribution`` histogram output).
    - ``"mitra"``: ``MitraFinetune`` (Mitra-v2, Amazon / AutoGluon, **Apache-2.0**
      code and weights; pass ``checkpoint_path`` pointing to a local checkpoint).
    - ``"tabpfn"``: ``TabPFNRegressor`` (Prior Labs; Apache-2.0 inference code;
      v2 weights use Prior Labs' modified Apache-2.0 + attribution license, while
      v2.5/v3+ weights are under a non-commercial license).
    - ``"custom"``: User-supplied estimator instance or zero-argument factory
      passed through ``estimator=...``.
    """

    name = "PFN"

    def _initialize(self):
        super()._initialize()
        declare = self.options.declare

        declare(
            "backend",
            "auto",
            values=("auto", "tabicl", "tabdpt", "mitra", "tabpfn", "custom"),
            types=str,
            desc="PFN backend to instantiate: 'auto' (prefers BSD-3-Clause 'tabicl', "
            "then 'tabdpt', 'mitra', 'tabpfn'), an explicit backend name, or 'custom' "
            "when supplying an estimator.",
        )
        declare(
            "estimator",
            None,
            types=(object,),
            desc="Optional user-provided PFN / probabilistic regressor instance or "
            "zero-argument factory callable. Overrides automatic backend construction.",
        )
        declare(
            "estimator_kwargs",
            None,
            types=(type(None), dict),
            desc="Optional dict of keyword arguments forwarded to the backend estimator "
            "constructor (e.g., n_estimators, kv_cache, n_ensembles, batch_size).",
        )
        declare(
            "device",
            "auto",
            types=str,
            desc="Compute device passed to the backend when supported ('auto', 'cpu', 'cuda', 'mps').",
        )
        declare(
            "checkpoint_path",
            None,
            types=(type(None), str),
            desc="Optional local path/directory for pretrained PFN weights (enables offline/HPC runs).",
        )
        declare(
            "seed",
            42,
            types=(type(None), Integral),
            desc="Random seed forwarded to the underlying PFN estimator.",
        )
        declare(
            "n_quantiles",
            99,
            types=Integral,
            desc="Number of quantile levels in (0, 1) used for quantile-based EI and fallback variance.",
        )
        declare(
            "categorical_encoding",
            "auto",
            values=("auto", "dataframe", "numeric"),
            types=str,
            desc="How CategoricalVariable columns are passed to the backend: "
            "'auto' uses unordered pandas.Categorical DataFrames when pandas is available "
            "and categorical columns exist; 'dataframe' requires pandas; 'numeric' keeps "
            "integer-coded float64 arrays.",
        )
        declare(
            "categorical_features",
            None,
            types=(type(None), list, tuple, np.ndarray),
            desc="Optional 0-based indices of categorical input columns when design_space is not set.",
        )
        declare(
            "xlimits",
            None,
            types=(type(None), list, np.ndarray),
            desc="Continuous variable bounds [nx, 2] (used when design_space is None).",
        )
        declare(
            "design_space",
            None,
            types=(type(None), BaseDesignSpace, list, np.ndarray),
            desc="SMT DesignSpace defining continuous, integer, ordinal, and categorical variables.",
        )

        self.supports["variances"] = True
        self.supports["derivatives"] = False
        self.supports["training_derivatives"] = False
        self.supports["variance_derivatives"] = False
        self.supports["output_derivatives"] = False

        self._models = None
        self._resolved_backend = None
        self._cat_indices = ()
        self._cat_categories = {}
        self._ord_numeric_maps = {}
        self._use_dataframe = False
        self._col_names = None

    @property
    def design_space(self) -> BaseDesignSpace:
        xt = self.training_points.get(None)
        if xt is not None:
            xt = xt[0][0]

        if self.options["design_space"] is None:
            self.options["design_space"] = ensure_design_space(
                xt=xt, xlimits=self.options["xlimits"]
            )
        elif not isinstance(self.options["design_space"], BaseDesignSpace):
            ds_input = self.options["design_space"]
            self.options["design_space"] = ensure_design_space(
                xt=xt, xlimits=ds_input, design_space=ds_input
            )
        return self.options["design_space"]

    def _validate_options(self, nx: int):
        seed = self.options["seed"]
        if isinstance(seed, (bool, np.bool_)):
            raise ValueError(f"PFN seed must be an int or None, got {seed!r}.")
        n_q = self.options["n_quantiles"]
        if isinstance(n_q, (bool, np.bool_)) or int(n_q) < 3:
            raise ValueError(f"PFN n_quantiles must be an integer >= 3, got {n_q!r}.")

        cat_opt = self.options["categorical_features"]
        if cat_opt is not None:
            cat_arr = np.asarray(cat_opt)
            if cat_arr.ndim != 1 or cat_arr.dtype == np.bool_:
                raise ValueError(
                    "categorical_features must be a 1D sequence of column indices."
                )
            if cat_arr.size > 0 and not np.issubdtype(cat_arr.dtype, np.integer):
                raise ValueError("categorical_features must contain integer indices.")
            cat_list = [int(i) for i in cat_arr.tolist()]
            if any(i < 0 or i >= nx for i in cat_list):
                raise ValueError(
                    f"categorical_features indices {cat_list} out of bounds for nx={nx}."
                )
            if len(set(cat_list)) != len(cat_list):
                raise ValueError(
                    f"categorical_features contains duplicate indices: {cat_list}."
                )

        if self.options["categorical_encoding"] == "dataframe" and not PANDAS_AVAILABLE:
            raise ImportError(
                "categorical_encoding='dataframe' requires pandas to be installed."
            )

    def _resolve_backend_name(self) -> str:
        estimator = self.options["estimator"]
        backend = self.options["backend"]
        if estimator is not None:
            return "custom" if backend == "auto" else backend
        if backend == "custom":
            raise ValueError(
                "backend='custom' requires passing an estimator instance or factory via estimator=..."
            )
        if backend == "auto":
            availability = {
                "tabicl": TABICL_AVAILABLE,
                "tabdpt": TABDPT_AVAILABLE,
                "mitra": MITRA_AVAILABLE,
                "tabpfn": TABPFN_AVAILABLE,
            }
            for cand in _BACKEND_PRIORITY:
                if availability[cand]:
                    return cand
            raise RuntimeError(
                "No PFN backend is installed. Install the default BSD-3-Clause TabICLv2 "
                'backend with: pip install smt["pfn"]  (or install tabdpt / mitra-finetune / '
                "tabpfn, or pass a custom estimator via estimator=...)."
            )
        return backend

    def _configure_variable_metadata(self, xt: np.ndarray):
        """Extract categorical & ordinal column metadata from DesignSpace or options."""
        nx = xt.shape[1]
        cat_indices = []
        cat_categories = {}
        ord_numeric_maps = {}

        ds = self.design_space if self.options["design_space"] is not None else None
        if isinstance(ds, BaseDesignSpace):
            if len(ds.design_variables) != nx:
                raise ValueError(
                    f"DesignSpace has {len(ds.design_variables)} variables, "
                    f"but training data has nx={nx} columns."
                )
            for idx, var in enumerate(ds.design_variables):
                if isinstance(var, CategoricalVariable):
                    cat_indices.append(idx)
                    cat_categories[idx] = [str(v) for v in var.values]
                elif isinstance(var, OrdinalVariable):
                    try:
                        num_vals = [float(v) for v in var.values]
                        if all(np.isfinite(num_vals)):
                            ord_numeric_maps[idx] = np.asarray(num_vals, dtype=float)
                    except (TypeError, ValueError):
                        pass
                elif not isinstance(var, (FloatVariable, IntegerVariable)):
                    raise ValueError(f"Unsupported variable type: {var.__class__}")

        if self.options["categorical_features"] is not None:
            for idx in (int(i) for i in self.options["categorical_features"]):
                if idx not in cat_indices:
                    cat_indices.append(idx)
                    uniq = np.unique(np.rint(xt[:, idx]).astype(int))
                    cat_categories[idx] = [f"cat_{u}" for u in uniq.tolist()]

        self._cat_indices = tuple(sorted(cat_indices))
        self._cat_categories = cat_categories
        self._ord_numeric_maps = ord_numeric_maps
        self._col_names = [f"x{i}" for i in range(nx)]

        enc = self.options["categorical_encoding"]
        if enc == "dataframe":
            self._use_dataframe = True
        elif enc == "numeric":
            self._use_dataframe = False
        else:
            # "auto": pass pandas DataFrame with unordered Categorical columns when available
            self._use_dataframe = bool(self._cat_indices) and PANDAS_AVAILABLE

    def _prepare_inputs(self, x: np.ndarray):
        """Convert SMT numeric/folded array ``(n, nx)`` into backend input format."""
        arr = np.atleast_2d(np.asarray(x, dtype=float)).copy()
        for idx, val_map in self._ord_numeric_maps.items():
            # Project ordinal indices to nearest valid level and map to physical numeric values
            lvl = np.clip(np.rint(arr[:, idx]).astype(int), 0, val_map.size - 1)
            arr[:, idx] = val_map[lvl]

        if not self._use_dataframe:
            for idx in self._cat_indices:
                n_cat = len(self._cat_categories[idx])
                if n_cat > 0:
                    arr[:, idx] = np.clip(np.rint(arr[:, idx]), 0, n_cat - 1)
            return arr

        cols = {}
        cat_set = set(self._cat_indices)
        for idx, name in enumerate(self._col_names):
            if idx in cat_set:
                cats = self._cat_categories[idx]
                lvl = np.clip(np.rint(arr[:, idx]).astype(int), 0, len(cats) - 1)
                labels = [cats[i] for i in lvl]
                cols[name] = pd.Categorical(labels, categories=cats, ordered=False)
            else:
                cols[name] = arr[:, idx]
        return pd.DataFrame(cols)

    def _build_estimator(self, backend: str):
        """Instantiate or clone one backend estimator for a single output column."""
        user_est = self.options["estimator"]
        if user_est is not None:
            if callable(user_est) and not hasattr(user_est, "fit"):
                return user_est()
            return copy.deepcopy(user_est)

        kwargs = dict(self.options["estimator_kwargs"] or {})
        device = self.options["device"]
        ckpt = self.options["checkpoint_path"]
        seed = self.options["seed"]

        if backend == "tabicl":
            if not TABICL_AVAILABLE:
                raise RuntimeError(
                    f"TabICL backend not installed. Install with: {_BACKEND_INSTALL_HINTS['tabicl']}"
                )
            if device != "auto" and "device" not in kwargs:
                kwargs["device"] = device
            if ckpt is not None and "model_path" not in kwargs:
                kwargs["model_path"] = ckpt
            if seed is not None and "random_state" not in kwargs:
                kwargs["random_state"] = int(seed)
            return TabICLRegressor(**kwargs)

        if backend == "tabdpt":
            if not TABDPT_AVAILABLE:
                raise RuntimeError(
                    f"TabDPT backend not installed. Install with: {_BACKEND_INSTALL_HINTS['tabdpt']}"
                )
            if device != "auto" and "device" not in kwargs:
                kwargs["device"] = device
            if ckpt is not None and "model_weight_path" not in kwargs:
                kwargs["model_weight_path"] = ckpt
            return TabDPTRegressor(**kwargs)

        if backend == "mitra":
            if not MITRA_AVAILABLE:
                raise RuntimeError(
                    f"Mitra backend not installed. Install with: {_BACKEND_INSTALL_HINTS['mitra']}"
                )
            if ckpt is not None and "checkpoint_dir" not in kwargs:
                kwargs["checkpoint_dir"] = ckpt
            if "problem_type" not in kwargs:
                kwargs["problem_type"] = "regression"
            if (
                seed is not None
                and "seed" not in kwargs
                and _accepts_kwarg(MitraFinetune.__init__, "seed")
            ):
                kwargs["seed"] = int(seed)
            return MitraFinetune(**kwargs)

        if backend == "tabpfn":
            if not TABPFN_AVAILABLE:
                raise RuntimeError(
                    f"TabPFN backend not installed. Install with: {_BACKEND_INSTALL_HINTS['tabpfn']}"
                )
            if device != "auto" and "device" not in kwargs:
                kwargs["device"] = device
            if ckpt is not None and "model_path" not in kwargs:
                kwargs["model_path"] = ckpt
            if seed is not None and "random_state" not in kwargs:
                kwargs["random_state"] = int(seed)
            if self._cat_indices and "categorical_features_indices" not in kwargs:
                kwargs["categorical_features_indices"] = list(self._cat_indices)
            return TabPFNRegressor(**kwargs)

        raise ValueError(f"Unsupported PFN backend: {backend!r}.")

    def _train(self):
        xt, yt = self.training_points[None][0]
        xt = np.atleast_2d(np.asarray(xt, dtype=float))
        yt = np.atleast_2d(np.asarray(yt, dtype=float))
        if xt.shape[0] < 1:
            raise ValueError("PFN requires at least 1 training sample.")
        if not np.all(np.isfinite(yt)):
            raise ValueError("PFN training targets yt must be finite.")

        self._validate_options(xt.shape[1])
        backend = self._resolve_backend_name()
        self._configure_variable_metadata(xt)

        X_in = self._prepare_inputs(xt)
        ny = yt.shape[1]
        models = []
        for j in range(ny):
            est = self._build_estimator(backend)
            est.fit(X_in, yt[:, j])
            models.append(est)

        self._resolved_backend = backend
        self._models = models

    def _require_trained(self):
        if not self._models:
            raise RuntimeError(
                "PFN model has not been trained yet. Call train() first."
            )

    def _default_quantile_grid(self) -> np.ndarray:
        n_q = int(self.options["n_quantiles"])
        return np.linspace(1.0 / (n_q + 1), n_q / (n_q + 1), n_q)

    def _extract_bar_distribution(self, est, X_in):
        """Return ``(logits, borders)`` if estimator exposes a bar distribution, else ``None``."""
        if _accepts_kwarg(est.predict, "output_type"):
            try:
                full = est.predict(X_in, output_type="full")
            except (TypeError, ValueError, NotImplementedError):
                full = None
            if isinstance(full, dict):
                logits = full.get("logits")
                borders = full.get("borders")
                if (
                    borders is None
                    and "criterion" in full
                    and hasattr(full["criterion"], "borders")
                ):
                    borders = full["criterion"].borders
                if logits is not None and borders is not None:
                    return _to_numpy(logits), _to_numpy(borders)
        return None

    def _predict_single_quantiles(self, est, X_in, alphas: np.ndarray) -> np.ndarray:
        """Predict quantiles of shape ``(n, len(alphas))`` from one fitted backend."""
        # 1. Native TabICL style: predict(X, output_type="quantiles", alphas=...)
        if _accepts_kwarg(est.predict, "output_type") and _accepts_kwarg(
            est.predict, "alphas"
        ):
            q = est.predict(X_in, output_type="quantiles", alphas=alphas.tolist())
            return np.atleast_2d(_to_numpy(q))

        # 2. Native TabPFN style: predict(X, output_type="quantiles", quantiles=...) -> list[ndarray]
        if _accepts_kwarg(est.predict, "output_type") and _accepts_kwarg(
            est.predict, "quantiles"
        ):
            q_raw = est.predict(
                X_in, output_type="quantiles", quantiles=alphas.tolist()
            )
            if isinstance(q_raw, (list, tuple)):
                return np.column_stack([_to_numpy(col).ravel() for col in q_raw])
            q_arr = np.atleast_2d(_to_numpy(q_raw))
            if q_arr.shape[0] == alphas.size and q_arr.shape[1] != alphas.size:
                return q_arr.T
            return q_arr

        # 3. Direct bar distribution (TabDPT 1.3 FullPrediction / Mitra / custom)
        bars = self._extract_bar_distribution(est, X_in)
        if bars is not None:
            return _bar_distribution_quantiles(bars[0], bars[1], alphas)

        # 4. Dedicated predict_quantiles(X, alphas) hook on custom estimators
        if hasattr(est, "predict_quantiles") and callable(est.predict_quantiles):
            q = est.predict_quantiles(X_in, alphas)
            return np.atleast_2d(_to_numpy(q))

        # 5. Gaussian fallback via predict(X, return_std=True)
        if _accepts_kwarg(est.predict, "return_std"):
            mu, std = est.predict(X_in, return_std=True)
            mu = _to_numpy(mu).ravel()
            std = np.maximum(_to_numpy(std).ravel(), 0.0)
            return mu[:, None] + std[:, None] * norm.ppf(alphas)[None, :]

        raise RuntimeError(
            f"Backend estimator {type(est).__name__} does not expose quantiles, a bar "
            "distribution, or return_std=True."
        )

    def _predict_single_mean(self, est, X_in) -> np.ndarray:
        if _accepts_kwarg(est.predict, "output_type"):
            try:
                return _to_numpy(est.predict(X_in, output_type="mean")).ravel()
            except (TypeError, ValueError):
                pass
        return _to_numpy(est.predict(X_in)).ravel()

    def _predict_single_variance(self, est, X_in) -> np.ndarray:
        # 1. Native variance output (TabICLRegressor)
        if _accepts_kwarg(est.predict, "output_type"):
            try:
                var = est.predict(X_in, output_type="variance")
                return np.maximum(_to_numpy(var).ravel(), 0.0)
            except (TypeError, ValueError, KeyError, NotImplementedError):
                pass

        # 2. Exact bar-distribution variance (TabDPT 1.3 / TabPFN / Mitra)
        if _accepts_kwarg(est.predict, "output_type"):
            try:
                full = est.predict(X_in, output_type="full")
            except (TypeError, ValueError, KeyError, NotImplementedError):
                full = None
            if isinstance(full, dict):
                logits = full.get("logits")
                crit = full.get("criterion")
                if (
                    logits is not None
                    and crit is not None
                    and hasattr(crit, "variance")
                ):
                    return np.maximum(_to_numpy(crit.variance(logits)).ravel(), 0.0)
                borders = full.get("borders")
                if borders is None and crit is not None and hasattr(crit, "borders"):
                    borders = crit.borders
                if logits is not None and borders is not None:
                    _, var = _bar_distribution_moments(logits, borders)
                    return var

        # 3. Standard sklearn return_std=True (e.g. custom GP / ensemble)
        if _accepts_kwarg(est.predict, "return_std"):
            _, std = est.predict(X_in, return_std=True)
            return np.maximum(_to_numpy(std).ravel(), 0.0) ** 2

        # 4. Quantile integration fallback
        try:
            alphas = self._default_quantile_grid()
            q = self._predict_single_quantiles(est, X_in, alphas)
            _, var = _quantiles_to_mean_variance(q, alphas)
            return var
        except RuntimeError as exc:
            raise RuntimeError(
                f"Backend estimator {type(est).__name__} does not expose predictive "
                "variances, bar distributions, quantiles, or return_std=True."
            ) from exc

    def _predict_values(self, x: np.ndarray) -> np.ndarray:
        self._require_trained()
        X_in = self._prepare_inputs(x)
        cols = [self._predict_single_mean(est, X_in) for est in self._models]
        return np.column_stack(cols)

    def _predict_variances(self, x: np.ndarray) -> np.ndarray:
        self._require_trained()
        X_in = self._prepare_inputs(x)
        cols = [self._predict_single_variance(est, X_in) for est in self._models]
        return np.column_stack(cols)

    def predict_quantiles(self, x: np.ndarray, alphas=(0.1, 0.5, 0.9)) -> np.ndarray:
        """Predict posterior quantiles at query points ``x``.

        Parameters
        ----------
        x : np.ndarray of shape (nt, nx) or (nt,)
            Query input points.
        alphas : sequence of float, optional
            Quantile levels strictly in ``(0, 1)`` (default ``(0.1, 0.5, 0.9)``).

        Returns
        -------
        np.ndarray
            Array of shape ``(nt, len(alphas))`` for single-output models, or
            ``(nt, len(alphas), ny)`` for multi-output models.
        """
        self._require_trained()
        alpha_arr = np.asarray(alphas, dtype=float).ravel()
        if (
            alpha_arr.size == 0
            or not np.all(np.isfinite(alpha_arr))
            or np.any((alpha_arr <= 0.0) | (alpha_arr >= 1.0))
        ):
            raise ValueError(
                f"alphas must be a non-empty sequence of finite probabilities in (0, 1), got {alphas!r}."
            )
        x_2d = self._pre_predict(x)
        X_in = self._prepare_inputs(x_2d)
        with self.printer._timed_context("Predicting", key="prediction"):
            per_out = [
                self._predict_single_quantiles(est, X_in, alpha_arr)
                for est in self._models
            ]
        res = per_out[0] if len(per_out) == 1 else np.stack(per_out, axis=-1)
        return self._post_predict(x_2d, res)

    def predict_ei(
        self, x: np.ndarray, f_min: float | np.ndarray | None = None
    ) -> np.ndarray:
        """Compute minimization Expected Improvement ``E[max(f_min - Y(x), 0)]``.

        Uses exact piecewise-uniform bar integration when the backend exposes a
        ``BarDistribution`` (``tabdpt``, ``tabpfn``), exact piecewise-linear
        integration over ``n_quantiles`` quantiles when the backend exposes
        quantiles (``tabicl``), and falls back to closed-form Gaussian EI if only
        ``(mean, std)`` are available.

        Parameters
        ----------
        x : np.ndarray of shape (nt, nx) or (nt,)
            Candidate input points.
        f_min : float or array-like of length ny, optional
            Incumbent best objective value(s). Defaults to ``min(y_train)`` per output.

        Returns
        -------
        np.ndarray of shape (nt, ny)
            Expected Improvement at each candidate point.
        """
        self._require_trained()
        x_2d = self._pre_predict(x)
        X_in = self._prepare_inputs(x_2d)
        ny = len(self._models)

        if f_min is None:
            yt = np.atleast_2d(self.training_points[None][0][1])
            fmin_vec = np.min(yt, axis=0)
        else:
            fmin_arr = np.asarray(f_min, dtype=float).ravel()
            if fmin_arr.size == 1:
                fmin_vec = np.full(ny, float(fmin_arr[0]), dtype=float)
            elif fmin_arr.size == ny:
                fmin_vec = fmin_arr
            else:
                raise ValueError(
                    f"f_min must be a scalar or have length ny={ny}, got {fmin_arr.size}."
                )
        if not np.all(np.isfinite(fmin_vec)):
            raise ValueError(f"f_min must be finite, got {f_min!r}.")

        alphas = self._default_quantile_grid()
        with self.printer._timed_context("Predicting", key="prediction"):
            cols = []
            for j, est in enumerate(self._models):
                fm = float(fmin_vec[j])
                bars = self._extract_bar_distribution(est, X_in)
                if bars is not None:
                    cols.append(_bar_distribution_ei(bars[0], bars[1], fm))
                elif (
                    _accepts_kwarg(est.predict, "output_type")
                    and (
                        _accepts_kwarg(est.predict, "alphas")
                        or _accepts_kwarg(est.predict, "quantiles")
                    )
                ) or (
                    hasattr(est, "predict_quantiles")
                    and callable(est.predict_quantiles)
                ):
                    q = self._predict_single_quantiles(est, X_in, alphas)
                    cols.append(_quantiles_to_ei(q, alphas, fm))
                else:
                    mu = self._predict_single_mean(est, X_in)
                    var = self._predict_single_variance(est, X_in)
                    cols.append(_gaussian_ei(mu, var, fm))
            ei = np.column_stack(cols)
        return self._post_predict(x_2d, ei)

    def save(self, filename: str):
        """Save the trained PFN wrapper to disk using SMT persistence."""
        if self._resolved_backend == "tabpfn":
            warnings.warn(
                "Persisting a TabPFN-backed model may serialize model checkpoints; "
                "ensure compliance with the checkpoint license.",
                UserWarning,
                stacklevel=2,
            )
        persistence.save(self, filename)

    @staticmethod
    def load(filename: str):
        """Load a previously saved PFN wrapper from disk."""
        return persistence.load(filename)
