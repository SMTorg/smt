from abc import ABCMeta, abstractmethod
import warnings

import numpy as np

from smt.utils.quadrature import gauss_legendre_grid


class Kernel(metaclass=ABCMeta):
    def __init__(self, theta):
        self.theta = np.atleast_1d(theta)

    @property
    def theta(self):
        return self._theta

    @theta.setter
    def theta(self, theta):
        self._theta = np.asarray(theta, dtype=float).ravel()

    def __add__(self, k):
        if not isinstance(k, Kernel):
            return Sum(self, Constant(k))
        else:
            return Sum(self, k)

    def __radd__(self, k):
        if not isinstance(k, Kernel):
            return Sum(self, Constant(k))
        else:
            return Sum(self, k)

    def __mul__(self, k):
        if not isinstance(k, Kernel):
            return Product(self, Constant(k))
        else:
            return Product(self, k)

    def __rmul__(self, k):
        if not isinstance(k, Kernel):
            return Product(self, Constant(k))
        else:
            return Product(self, k)

    def __eq__(self, k):
        if type(self) is type(k):
            return np.array_equal(self.theta, k.theta)
        else:
            return False

    @abstractmethod
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        """evaluate the kernel or its derivatives"""


class PowExp(Kernel):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        theta = self.theta
        r = np.zeros((d.shape[0], 1))
        n_components = d.shape[1]

        # Construct/split the correlation matrix
        i, nb_limit = 0, int(1e4)
        while i * nb_limit <= d.shape[0]:
            r[i * nb_limit : (i + 1) * nb_limit, 0] = np.exp(
                -np.sum(
                    theta.reshape(1, n_components)
                    * d[i * nb_limit : (i + 1) * nb_limit, :],
                    axis=1,
                )
            )
            i += 1

        i = 0
        if grad_ind is not None:
            while i * nb_limit <= d.shape[0]:
                r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                    -d[i * nb_limit : (i + 1) * nb_limit, grad_ind]
                    * r[i * nb_limit : (i + 1) * nb_limit, 0]
                )
                i += 1

        i = 0
        if hess_ind is not None:
            while i * nb_limit <= d.shape[0]:
                r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                    -d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                    * r[i * nb_limit : (i + 1) * nb_limit, 0]
                )
                i += 1

        if derivative_params is not None:
            dd = derivative_params["dd"]
            r = r.T
            dr = -np.einsum("i,ij->ij", r[0], dd)
            return r.T, dr

        return r


class SquarExp(Kernel):
    """Squared-exponential (RBF) correlation kernel on absolute componentwise lags.

    Computes ``r(d) = exp(-sum_p theta_p * d_p^2)`` directly on non-negative lags
    ``d = |x - x'|``, providing C^infinity smoothness when instantiated or composed
    as a ``Kernel`` object alongside other SMT kernels.
    """

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, n_components = d.shape
        theta = np.asarray(self.theta, dtype=float).ravel()
        if theta.size != n_components:
            raise ValueError(
                f"SquarExp theta length ({theta.size}) must equal input dimension ({n_components})."
            )

        nb_limit = int(1e4)
        theta_r = theta.reshape(1, n_components)
        r = np.empty((n_rows, 1), dtype=float)
        dr = (
            np.empty((n_rows, n_components), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_blk = d[start:end]
            d_sq = d_blk**2
            r_blk = np.exp(-np.sum(theta_r * d_sq, axis=1, keepdims=True))

            if grad_ind is not None:
                out_blk = -d_sq[:, grad_ind : grad_ind + 1] * r_blk
                if hess_ind is not None:
                    out_blk = -d_sq[:, hess_ind : hess_ind + 1] * out_blk
                r[start:end] = out_blk
            else:
                r[start:end] = r_blk
                if dr is not None:
                    dr[start:end] = -2.0 * theta_r * dx[start:end] * r_blk

        if dr is not None:
            return r, dr
        return r


class RatQuad(Kernel):
    """Product Rational Quadratic correlation kernel for multi-scale modeling.

    Computes:
        ``r(d) = prod_{p=1}^D (1 + d_p^2 / (2 * alpha_p * scale_p))^(-alpha_p)``
    with ``theta = [alpha_1, ..., alpha_D, scale_1, ..., scale_D]`` (length ``2 * D``).
    In 1D, this matches ``(1 + d^2 / (2 * alpha * scale))^(-alpha)``
    (Gonel, Saves & Morlier, AeroBest 2025, arXiv:2507.09694).

    Notes
    -----
    In ``KRG``, ``theta_bounds`` applies uniformly to both shape parameters ``alpha``
    and length-scale factors ``scale``; widen ``theta_bounds`` if larger ``alpha``
    (approaching ``SquarExp``) or very small scales are needed.
    """

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, n_components = d.shape
        theta = np.asarray(self.theta, dtype=float).ravel()
        if theta.size != 2 * n_components:
            raise ValueError(
                f"RatQuad theta length ({theta.size}) must equal 2 * n_dim ({2 * n_components})."
            )

        alpha = np.maximum(theta[:n_components], 1e-15)
        scale = np.maximum(theta[n_components:], 1e-15)
        alpha_r = alpha.reshape(1, n_components)
        scale_r = scale.reshape(1, n_components)

        nb_limit = int(1e4)
        r = np.empty((n_rows, 1), dtype=float)
        dr = (
            np.empty((n_rows, n_components), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_sq = d[start:end] ** 2
            u = 1.0 + d_sq / (2.0 * alpha_r * scale_r)
            r_blk = np.prod(u ** (-alpha_r), axis=1, keepdims=True)

            if grad_ind is not None:
                # Log-derivatives: A_p = d(ln f_p)/d(alpha_p), B_p = d(ln f_p)/d(scale_p)
                if grad_ind < n_components:
                    up_i = u[:, grad_ind : grad_ind + 1]
                    g_i = 1.0 - 1.0 / up_i - np.log(up_i)
                else:
                    p_i = grad_ind - n_components
                    g_i = d_sq[:, p_i : p_i + 1] / (
                        2.0 * (scale[p_i] ** 2) * u[:, p_i : p_i + 1]
                    )

                if hess_ind is None:
                    r[start:end] = g_i * r_blk
                    continue

                if hess_ind < n_components:
                    up_j = u[:, hess_ind : hess_ind + 1]
                    g_j = 1.0 - 1.0 / up_j - np.log(up_j)
                else:
                    p_j = hess_ind - n_components
                    g_j = d_sq[:, p_j : p_j + 1] / (
                        2.0 * (scale[p_j] ** 2) * u[:, p_j : p_j + 1]
                    )

                dim_i = grad_ind % n_components
                dim_j = hess_ind % n_components
                if dim_i != dim_j:
                    r[start:end] = g_i * g_j * r_blk
                    continue

                up = u[:, dim_i : dim_i + 1]
                if grad_ind < n_components and hess_ind < n_components:
                    extra = ((up - 1.0) ** 2) / (alpha[dim_i] * (up**2))
                elif grad_ind >= n_components and hess_ind >= n_components:
                    extra = -g_i * (up + 1.0) / (scale[dim_i] * up)
                else:
                    extra = ((up - 1.0) ** 2) / (scale[dim_i] * (up**2))
                r[start:end] = (g_i * g_j + extra) * r_blk
            else:
                r[start:end] = r_blk
                if dr is not None:
                    dr[start:end] = -(dx[start:end] / (scale_r * u)) * r_blk

        if dr is not None:
            return r, dr
        return r


class SpectralMixture(Kernel):
    """Normalized Spectral Mixture correlation kernel (Wilson & Adams, ICML 2013).

    For ``D``-dimensional lags ``d`` and ``Q`` spectral components:
        ``r(d) = (sum_{q=1}^Q w_q * prod_{p=1}^D exp(-2*pi^2 * d_p^2 * v_{q,p}) * cos(2*pi * d_p * mu_{q,p}))
                 / (sum_{q=1}^Q w_q)``,
    with ``w_1 = 1`` fixed to remove global scale invariance (eliminating the singular
    weight Hessian and redundant zero-gradient parameter when ``Q = 1``).
    Guaranteed positive semi-definite by Bochner's theorem with ``r(0) = 1`` and
    ``r(d) in [-1, 1]``.

    Parameter vector ``theta`` has length ``(Q - 1) + 2 * Q * D`` laid out as:
        ``[w_2..w_Q, v_{1,1}..v_{Q,D}, mu_{1,1}..mu_{Q,D}]``.
    For ``Q = 1``, no weight parameters are stored (``theta = [v_{1,1}..v_{1,D}, mu_{1,1}..mu_{1,D}]``).

    Notes
    -----
    The marginal likelihood of spectral kernels is typically multimodal; using multi-start
    optimization (e.g., ``n_start >= 5`` in ``KRG``) is recommended. Because ``KRG`` shares
    a single ``theta_bounds`` interval across relative weights ``w``, spectral variances ``v``,
    and standardized frequencies ``mu``, ensure ``theta_bounds`` spans the expected
    standardized frequencies (e.g., ``mu > 20`` for long high-frequency series).
    """

    def __init__(self, theta, n_components=None, n_dims=1):
        arr = np.asarray(theta, dtype=float).ravel()
        d_dim = int(n_dims)
        if d_dim < 1:
            raise ValueError(f"SpectralMixture n_dims must be >= 1, got {d_dim}.")
        per_comp = 1 + 2 * d_dim
        if n_components is None:
            if arr.size == 0 or (arr.size + 1) % per_comp != 0:
                raise ValueError(
                    f"SpectralMixture theta length must equal (Q - 1) + 2*Q*D for n_dims={d_dim}, "
                    f"got {arr.size}."
                )
            q = (arr.size + 1) // per_comp
        else:
            q = int(n_components)
            expected = (q - 1) + 2 * q * d_dim
            if q < 1 or arr.size != expected:
                raise ValueError(
                    f"SpectralMixture expected {expected} parameters for Q={q}, D={d_dim}, "
                    f"got {arr.size}."
                )
        self.n_dims = d_dim
        self.n_components = q
        super().__init__(arr)

    @property
    def normalized_weights(self):
        """Return normalized mixture weights ``w / sum(w)`` of length ``Q``."""
        q = self.n_components
        if q == 1:
            return np.array([1.0], dtype=float)
        th = np.asarray(self.theta, dtype=float).ravel()
        raw = np.concatenate([[1.0], np.maximum(th[: q - 1], 1e-15)])
        return raw / float(np.sum(raw))

    @classmethod
    def from_periodogram(cls, X, y, n_components=2):
        """Initialize a SpectralMixture kernel from the detrended FFT periodogram.

        Frequencies are scaled to SMT's standardized input coordinates using sample
        standard deviation ``ddof=1`` (matching ``smt.utils.misc.standardization``).
        Duplicate coordinate values (e.g., regular grids) are aggregated by mean
        before uniform resampling. Note that on non-uniform or multi-dimensional
        designs (such as LHS), linear resampling onto a uniform grid and marginal
        axis-by-axis analysis smooth the empirical spectrum; pairing this warm-start
        with multi-start optimization (``n_start >= 5`` in ``KRG``) is advised.
        """
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float).ravel()
        n_samples, n_dims = X_arr.shape
        q = int(n_components)
        if q < 1:
            raise ValueError(f"n_components must be >= 1, got {q}.")

        w_free = [1.0] * max(q - 1, 0)
        vs = []
        mus = []
        per_dim_freqs = []
        for p in range(n_dims):
            u = X_arr[:, p]
            std_u = float(np.std(u, ddof=1)) if n_samples > 1 else 1.0
            if std_u < 1e-12:
                std_u = 1.0
            dim_mus = []

            # Aggregate duplicate abscissas (e.g., Cartesian grids) so np.interp gets strictly increasing x
            u_uniq, inv = np.unique(u, return_inverse=True)
            if u_uniq.size >= 8 and float(u_uniq[-1] - u_uniq[0]) > 1e-12:
                counts = np.bincount(inv)
                y_agg = np.bincount(inv, weights=y_arr) / counts
                poly = np.polyfit(u_uniq, y_agg, 1)
                resid = y_agg - np.polyval(poly, u_uniq)
                u_grid = np.linspace(u_uniq[0], u_uniq[-1], u_uniq.size)
                r_grid = np.interp(u_grid, u_uniq, resid)
                dt = float(u_grid[1] - u_grid[0])
                if dt > 0.0:
                    freqs = np.fft.rfftfreq(u_grid.size, d=dt)
                    power = np.abs(np.fft.rfft(r_grid)) ** 2
                    power[0] = 0.0
                    span = float(u_uniq[-1] - u_uniq[0])
                    valid = np.where(
                        (freqs >= 1.5 / max(span, 1e-9)) & (freqs <= 0.45 / dt)
                    )[0]
                    for idx in valid[np.argsort(power[valid])[::-1]]:
                        mu_std = max(float(freqs[idx] * std_u), 1e-3)
                        if all(
                            abs(mu_std - prev) / max(prev, 1e-9) > 0.15
                            for prev in dim_mus
                        ):
                            dim_mus.append(mu_std)
                        if len(dim_mus) >= q:
                            break
            if len(dim_mus) < q:
                warnings.warn(
                    f"SpectralMixture.from_periodogram found only {len(dim_mus)}/{q} "
                    f"distinct spectral peaks along dimension {p} ({u_uniq.size} unique "
                    f"points); filling remaining frequencies with default fallback values.",
                    UserWarning,
                    stacklevel=2,
                )
                while len(dim_mus) < q:
                    dim_mus.append(0.05 * (len(dim_mus) + 1))
            per_dim_freqs.append(dim_mus[:q])

        for qi in range(q):
            for p in range(n_dims):
                vs.append(0.02)
                mus.append(per_dim_freqs[p][qi])

        max_mu = max(mus) if mus else 0.0
        if max_mu > 20.0:
            suggested_hi = float(np.ceil(max_mu * 2.0))
            warnings.warn(
                f"SpectralMixture.from_periodogram initialized standardized frequency "
                f"mu={max_mu:.2f}, which exceeds KRG's default upper theta_bounds=20.0. "
                f"Pass theta_bounds=[1e-6, {suggested_hi:.1f}] to KRG to prevent random fallback.",
                UserWarning,
                stacklevel=2,
            )

        return cls(theta=w_free + vs + mus, n_components=q, n_dims=n_dims)

    def _unpack(self, d_dim):
        if d_dim != self.n_dims:
            raise ValueError(
                f"SpectralMixture was configured for n_dims={self.n_dims}, "
                f"but received lag array with {d_dim} columns."
            )
        q = self.n_components
        n_w = q - 1
        th = np.asarray(self.theta, dtype=float).ravel()
        expected = n_w + 2 * q * d_dim
        if th.size != expected:
            raise ValueError(
                f"SpectralMixture theta length ({th.size}) does not match (Q-1)+2*Q*D={expected}."
            )
        if q == 1:
            w = np.array([1.0], dtype=float)
        else:
            w = np.concatenate([[1.0], np.maximum(th[:n_w], 1e-15)])
        v = np.maximum(th[n_w : n_w + q * d_dim], 1e-15).reshape(q, d_dim)
        mu = th[n_w + q * d_dim : n_w + 2 * q * d_dim].reshape(q, d_dim)
        return w, v, mu

    @staticmethod
    def _prod_except(mat, skip_cols):
        """Product along the last axis excluding column indices in skip_cols."""
        out = np.ones(mat.shape[:-1] + (1,), dtype=float)
        for col in range(mat.shape[-1]):
            if col not in skip_cols:
                out *= mat[..., col : col + 1]
        return out

    @staticmethod
    def _all_prod_except(mat):
        """Compute leave-one-out products along the last axis in O(D) via prefix/suffix scans."""
        d_dim = mat.shape[-1]
        if d_dim == 1:
            return np.ones_like(mat)
        prefix = np.ones_like(mat)
        prefix[..., 1:] = np.cumprod(mat[..., :-1], axis=-1)
        suffix = np.ones_like(mat)
        suffix[..., :-1] = np.cumprod(mat[..., :0:-1], axis=-1)[..., ::-1]
        return prefix * suffix

    def _decode_param(self, idx, d_dim):
        q = self.n_components
        n_w = q - 1
        if idx < n_w:
            # Free weight index idx corresponds to mixture component (idx + 1) since w_0 = 1
            return ("w", idx + 1, -1)
        if idx < n_w + q * d_dim:
            rem = idx - n_w
            return ("v", rem // d_dim, rem % d_dim)
        rem = idx - n_w - q * d_dim
        if rem >= q * d_dim:
            raise IndexError(f"Parameter index {idx} out of range for SpectralMixture.")
        return ("mu", rem // d_dim, rem % d_dim)

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, d_dim = d.shape
        w, v, mu = self._unpack(d_dim)
        w_sum = float(np.sum(w))
        w_norm = w / w_sum

        nb_limit = int(1e4)
        out = np.empty((n_rows, 1), dtype=float)
        dr = (
            np.empty((n_rows, d_dim), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        # Decode derivative indices once before chunk loop
        k1 = q1 = p1 = k2 = q2 = p2 = None
        if grad_ind is not None:
            k1, q1, p1 = self._decode_param(grad_ind, d_dim)
            if hess_ind is not None:
                k2, q2, p2 = self._decode_param(hess_ind, d_dim)
                if k1 != "w" and k2 != "w" and q1 != q2:
                    return np.zeros((n_rows, 1), dtype=float)

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_blk = d[start:end]

            # Fast path when derivative only depends on a single component q1
            if grad_ind is not None and k1 != "w" and (hess_ind is None or k2 != "w"):
                v_q = v[q1 : q1 + 1]
                mu_q = mu[q1 : q1 + 1]
                exp_q = np.exp(-2.0 * (np.pi**2) * (d_blk**2) * v_q)
                cos_q = np.cos(2.0 * np.pi * d_blk * mu_q)
                sin_q = np.sin(2.0 * np.pi * d_blk * mu_q)
                g_q = exp_q * cos_q
                h_q = exp_q * sin_q
                c_q = np.prod(g_q, axis=1, keepdims=True)

                if hess_ind is None:
                    if k1 == "v":
                        dc = -2.0 * (np.pi**2) * (d_blk[:, p1 : p1 + 1] ** 2) * c_q
                    else:
                        p_excl = self._prod_except(g_q, {p1})
                        dc = (
                            -2.0
                            * np.pi
                            * d_blk[:, p1 : p1 + 1]
                            * h_q[:, p1 : p1 + 1]
                            * p_excl
                        )
                    out[start:end] = w_norm[q1] * dc
                    continue

                if k1 == "v" and k2 == "v":
                    d2c = (
                        4.0
                        * (np.pi**4)
                        * (d_blk[:, p1 : p1 + 1] ** 2)
                        * (d_blk[:, p2 : p2 + 1] ** 2)
                        * c_q
                    )
                elif k1 == "v" and k2 == "mu":
                    p_excl = self._prod_except(g_q, {p2})
                    d2c = (
                        4.0
                        * (np.pi**3)
                        * (d_blk[:, p1 : p1 + 1] ** 2)
                        * d_blk[:, p2 : p2 + 1]
                        * h_q[:, p2 : p2 + 1]
                        * p_excl
                    )
                elif k1 == "mu" and k2 == "v":
                    p_excl = self._prod_except(g_q, {p1})
                    d2c = (
                        4.0
                        * (np.pi**3)
                        * (d_blk[:, p2 : p2 + 1] ** 2)
                        * d_blk[:, p1 : p1 + 1]
                        * h_q[:, p1 : p1 + 1]
                        * p_excl
                    )
                elif p1 == p2:
                    d2c = -4.0 * (np.pi**2) * (d_blk[:, p1 : p1 + 1] ** 2) * c_q
                else:
                    p_excl = self._prod_except(g_q, {p1, p2})
                    d2c = (
                        4.0
                        * (np.pi**2)
                        * d_blk[:, p1 : p1 + 1]
                        * d_blk[:, p2 : p2 + 1]
                        * h_q[:, p1 : p1 + 1]
                        * h_q[:, p2 : p2 + 1]
                        * p_excl
                    )
                out[start:end] = w_norm[q1] * d2c
                continue

            # General chunked path (value, spatial derivatives, or weight derivatives)
            d3 = d_blk[:, None, :]
            exp_f = np.exp(-2.0 * (np.pi**2) * (d3**2) * v[None, :, :])
            cos_f = np.cos(2.0 * np.pi * d3 * mu[None, :, :])
            g_mat = exp_f * cos_f
            c_mat = np.prod(g_mat, axis=2)
            r_blk = np.sum(w_norm[None, :] * c_mat, axis=1, keepdims=True)

            if grad_ind is not None:
                if hess_ind is None:
                    # k1 == "w"
                    out[start:end] = (c_mat[:, q1 : q1 + 1] - r_blk) / w_sum
                elif k1 == "w" and k2 == "w":
                    out[start:end] = (
                        2.0 * r_blk - c_mat[:, q1 : q1 + 1] - c_mat[:, q2 : q2 + 1]
                    ) / (w_sum**2)
                else:
                    # Mixed (w, v/mu) or (v/mu, w)
                    qw, kb, qb, pb = (q1, k2, q2, p2) if k1 == "w" else (q2, k1, q1, p1)
                    delta = 1.0 if qw == qb else 0.0
                    if kb == "v":
                        dc = (
                            -2.0
                            * (np.pi**2)
                            * (d_blk[:, pb : pb + 1] ** 2)
                            * c_mat[:, qb : qb + 1]
                        )
                    else:
                        h_qb = exp_f[:, qb, pb : pb + 1] * np.sin(
                            2.0 * np.pi * d_blk[:, pb : pb + 1] * mu[qb, pb]
                        )
                        p_excl = self._prod_except(g_mat[:, qb, :], {pb})
                        dc = -2.0 * np.pi * d_blk[:, pb : pb + 1] * h_qb * p_excl
                    out[start:end] = ((delta - w_norm[qb]) / w_sum) * dc
            else:
                out[start:end] = r_blk
                if dr is not None:
                    dx_blk = dx[start:end]
                    dx3 = dx_blk[:, None, :]
                    exp_x = np.exp(-2.0 * (np.pi**2) * (dx3**2) * v[None, :, :])
                    cos_x = np.cos(2.0 * np.pi * dx3 * mu[None, :, :])
                    sin_x = np.sin(2.0 * np.pi * dx3 * mu[None, :, :])
                    g_x = exp_x * cos_x
                    dg_x = (
                        -4.0 * (np.pi**2) * dx3 * v[None, :, :] * cos_x
                        - 2.0 * np.pi * mu[None, :, :] * sin_x
                    ) * exp_x

                    # O(D) vectorized leave-one-dimension-out product across Q components
                    p_excl = self._all_prod_except(g_x)
                    dr[start:end] = np.sum(
                        w_norm[None, :, None] * dg_x * p_excl, axis=1
                    )

        if dr is not None:
            return out, dr
        return out


def _sinc_rad_and_derivs(t):
    """Evaluate s0(t) = sin(t)/t, s0'(t), and s0''(t) accurately including near t = 0."""
    t = np.asarray(t, dtype=float)
    small = np.abs(t) <= 1e-4
    t_safe = np.where(small, 1.0, t)
    sin_t = np.sin(t_safe)
    cos_t = np.cos(t_safe)
    t2 = t * t
    t4 = t2 * t2

    s0 = np.where(small, 1.0 - t2 / 6.0 + t4 / 120.0, sin_t / t_safe)
    s1 = np.where(
        small,
        -t / 3.0 + (t * t2) / 30.0 - (t * t4) / 840.0,
        (t_safe * cos_t - sin_t) / (t_safe * t_safe),
    )
    s2 = np.where(
        small,
        -1.0 / 3.0 + t2 / 10.0 - t4 / 168.0,
        ((2.0 - t_safe * t_safe) * sin_t - 2.0 * t_safe * cos_t) / (t_safe**3),
    )
    return s0, s1, s2


class Wendland(Kernel):
    """Compactly supported radial Wendland correlation kernel (C^2 or C^4).

    Computes the textbook positive-definite Wendland polynomial on the ARD
    ellipsoidal radius ``u = sqrt(sum_{p=1}^D theta_p * d_p^2)`` with automatic
    dimension-safe exponent (Wendland, 1995; Rasmussen & Williams, 2006, Sec. 4.2.4):

    - ``smoothness=2`` (C^2, default): ``m = floor(D / 2) + 3``,
      ``r(d) = (1 - u)_+^m * (m * u + 1)``
    - ``smoothness=4`` (C^4): ``m = floor(D / 2) + 5``,
      ``r(d) = (1 - u)_+^m * (((m^2 - 1) / 3) * u^2 + m * u + 1)``

    Guaranteed strictly positive definite on ``R^D`` for every dimension ``D >= 1``,
    with ``r(0) = 1``, ``r(d) in [0, 1]``, and exact zero support for ``u >= 1``.
    """

    def __init__(self, theta, smoothness=2):
        if isinstance(smoothness, (bool, np.bool_)) or smoothness not in (2, 4):
            raise ValueError(f"Wendland smoothness must be 2 or 4, got {smoothness!r}.")
        self.smoothness = int(smoothness)
        super().__init__(theta)

    def __eq__(self, k):
        return (
            type(self) is type(k)
            and self.smoothness == k.smoothness
            and np.array_equal(self.theta, k.theta)
        )

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, n_components = d.shape
        theta = np.asarray(self.theta, dtype=float).ravel()
        if theta.size != n_components:
            raise ValueError(
                f"Wendland theta length ({theta.size}) must equal input dimension ({n_components})."
            )
        if grad_ind is not None and not (0 <= grad_ind < n_components):
            raise IndexError(
                f"grad_ind={grad_ind} out of bounds for Wendland with {n_components} dimensions."
            )
        if hess_ind is not None and not (0 <= hess_ind < n_components):
            raise IndexError(
                f"hess_ind={hess_ind} out of bounds for Wendland with {n_components} dimensions."
            )

        theta_pos = np.maximum(theta, 0.0)
        theta_r = theta_pos.reshape(1, n_components)
        m = (n_components // 2) + (3 if self.smoothness == 2 else 5)

        nb_limit = int(1e4)
        out = np.zeros((n_rows, 1), dtype=float)
        dr = (
            np.zeros((n_rows, n_components), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_blk = d[start:end]
            d_sq = d_blk**2
            q = np.sum(theta_r * d_sq, axis=1)
            u = np.sqrt(np.maximum(q, 0.0))
            inside = u < 1.0
            if not np.any(inside):
                continue

            u_in = u[inside]
            om = 1.0 - u_in

            if grad_ind is not None:
                if hess_ind is None:
                    if self.smoothness == 2:
                        g_in = -float(m * (m + 1)) * (om ** (m - 1))
                    else:
                        g_in = (
                            -float((m + 1) * (m + 2))
                            / 3.0
                            * (om ** (m - 1))
                            * ((m - 1) * u_in + 1.0)
                        )
                    out[start:end][inside, 0] = 0.5 * d_sq[inside, grad_ind] * g_in
                else:
                    if self.smoothness == 2:
                        nz = u_in > 0.0
                        h_in = np.zeros_like(u_in)
                        if np.any(nz):
                            h_in[nz] = (
                                float(m * (m + 1) * (m - 1))
                                * (om[nz] ** (m - 2))
                                / u_in[nz]
                            )
                    else:
                        h_in = (
                            float((m - 1) * m * (m + 1) * (m + 2))
                            / 3.0
                            * (om ** (m - 2))
                        )
                    out[start:end][inside, 0] = (
                        0.25 * d_sq[inside, grad_ind] * d_sq[inside, hess_ind] * h_in
                    )
            else:
                if self.smoothness == 2:
                    r_in = (om**m) * (m * u_in + 1.0)
                else:
                    c2 = float(m * m - 1) / 3.0
                    r_in = (om**m) * (c2 * (u_in**2) + m * u_in + 1.0)
                out[start:end][inside, 0] = r_in

                if dr is not None:
                    if self.smoothness == 2:
                        g_in = -float(m * (m + 1)) * (om ** (m - 1))
                    else:
                        g_in = (
                            -float((m + 1) * (m + 2))
                            / 3.0
                            * (om ** (m - 1))
                            * ((m - 1) * u_in + 1.0)
                        )
                    dr[start:end][inside] = g_in[:, None] * (
                        theta_r * dx[start:end][inside]
                    )

        if dr is not None:
            return out, dr
        return out


class Cosine(Kernel):
    """Tensor-product single-frequency Cosine correlation kernel.

    Computes ``r(d) = prod_{p=1}^D cos(2 * pi * theta_p * d_p)``, corresponding via
    Bochner's theorem to a symmetric Dirac spectral measure at frequencies
    ``+/- theta_p``. Guaranteed positive semidefinite for every dimension ``D >= 1``
    with ``r(0) = 1`` and ``r(d) in [-1, 1]``. Composes cleanly with decay kernels
    such as ``SquarExp``, ``Matern32``, ``Matern52``, ``RatQuad``, or ``Wendland``
    via ``*`` to model damped oscillations.
    """

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, n_components = d.shape
        theta = np.asarray(self.theta, dtype=float).ravel()
        if theta.size != n_components:
            raise ValueError(
                f"Cosine theta length ({theta.size}) must equal input dimension ({n_components})."
            )
        if grad_ind is not None and not (0 <= grad_ind < n_components):
            raise IndexError(
                f"grad_ind={grad_ind} out of bounds for Cosine with {n_components} dimensions."
            )
        if hess_ind is not None and not (0 <= hess_ind < n_components):
            raise IndexError(
                f"hess_ind={hess_ind} out of bounds for Cosine with {n_components} dimensions."
            )

        theta_r = theta.reshape(1, n_components)
        two_pi = 2.0 * np.pi
        nb_limit = int(1e4)
        out = np.empty((n_rows, 1), dtype=float)
        dr = (
            np.empty((n_rows, n_components), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_blk = d[start:end]
            arg = two_pi * d_blk * theta_r
            cos_f = np.cos(arg)

            if grad_ind is not None:
                if hess_ind is None:
                    p_excl = SpectralMixture._prod_except(cos_f, {grad_ind})
                    out[start:end] = (
                        -two_pi
                        * d_blk[:, grad_ind : grad_ind + 1]
                        * np.sin(arg[:, grad_ind : grad_ind + 1])
                        * p_excl
                    )
                elif grad_ind == hess_ind:
                    r_blk = np.prod(cos_f, axis=1, keepdims=True)
                    out[start:end] = (
                        -(two_pi**2) * (d_blk[:, grad_ind : grad_ind + 1] ** 2) * r_blk
                    )
                else:
                    p_excl = SpectralMixture._prod_except(cos_f, {grad_ind, hess_ind})
                    out[start:end] = (
                        (two_pi**2)
                        * d_blk[:, grad_ind : grad_ind + 1]
                        * d_blk[:, hess_ind : hess_ind + 1]
                        * np.sin(arg[:, grad_ind : grad_ind + 1])
                        * np.sin(arg[:, hess_ind : hess_ind + 1])
                        * p_excl
                    )
            else:
                out[start:end] = np.prod(cos_f, axis=1, keepdims=True)
                if dr is not None:
                    dx_blk = dx[start:end]
                    arg_x = two_pi * dx_blk * theta_r
                    cos_x = np.cos(arg_x)
                    dg_x = -two_pi * theta_r * np.sin(arg_x)
                    p_excl = SpectralMixture._all_prod_except(cos_x)
                    dr[start:end] = dg_x * p_excl

        if dr is not None:
            return out, dr
        return out


class Sinc(Kernel):
    """Band-limited tensor-product Sinc correlation kernel.

    Computes ``r(d) = prod_{p=1}^D sin(pi * theta_p * d_p) / (pi * theta_p * d_p)``
    (with ``sinc(0) = 1``), corresponding via Bochner's theorem to a uniform boxcar
    spectral density on ``[-theta_p / 2, theta_p / 2]`` in each dimension. Guaranteed
    positive semidefinite for every dimension ``D >= 1`` with ``r(0) = 1`` and
    ``r(d) in [-1, 1]``.
    """

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, n_components = d.shape
        theta = np.asarray(self.theta, dtype=float).ravel()
        if theta.size != n_components:
            raise ValueError(
                f"Sinc theta length ({theta.size}) must equal input dimension ({n_components})."
            )
        if grad_ind is not None and not (0 <= grad_ind < n_components):
            raise IndexError(
                f"grad_ind={grad_ind} out of bounds for Sinc with {n_components} dimensions."
            )
        if hess_ind is not None and not (0 <= hess_ind < n_components):
            raise IndexError(
                f"hess_ind={hess_ind} out of bounds for Sinc with {n_components} dimensions."
            )

        theta_r = theta.reshape(1, n_components)
        nb_limit = int(1e4)
        out = np.empty((n_rows, 1), dtype=float)
        dr = (
            np.empty((n_rows, n_components), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_blk = d[start:end]
            t = np.pi * d_blk * theta_r
            s0, s1, s2 = _sinc_rad_and_derivs(t)

            if grad_ind is not None:
                if hess_ind is None:
                    p_excl = SpectralMixture._prod_except(s0, {grad_ind})
                    out[start:end] = (
                        np.pi
                        * d_blk[:, grad_ind : grad_ind + 1]
                        * s1[:, grad_ind : grad_ind + 1]
                        * p_excl
                    )
                elif grad_ind == hess_ind:
                    p_excl = SpectralMixture._prod_except(s0, {grad_ind})
                    out[start:end] = (
                        (np.pi**2)
                        * (d_blk[:, grad_ind : grad_ind + 1] ** 2)
                        * s2[:, grad_ind : grad_ind + 1]
                        * p_excl
                    )
                else:
                    p_excl = SpectralMixture._prod_except(s0, {grad_ind, hess_ind})
                    out[start:end] = (
                        (np.pi**2)
                        * d_blk[:, grad_ind : grad_ind + 1]
                        * d_blk[:, hess_ind : hess_ind + 1]
                        * s1[:, grad_ind : grad_ind + 1]
                        * s1[:, hess_ind : hess_ind + 1]
                        * p_excl
                    )
            else:
                out[start:end] = np.prod(s0, axis=1, keepdims=True)
                if dr is not None:
                    dx_blk = dx[start:end]
                    t_x = np.pi * dx_blk * theta_r
                    s0_x, s1_x, _ = _sinc_rad_and_derivs(t_x)
                    dg_x = np.pi * theta_r * s1_x
                    p_excl = SpectralMixture._all_prod_except(s0_x)
                    dr[start:end] = dg_x * p_excl

        if dr is not None:
            return out, dr
        return out


class BochnerKernel(Kernel):
    """General stationary Bochner spectral-integral correlation kernel.

    Evaluates a normalized discrete / quadrature Bochner representation of an
    axis-symmetric non-negative spectral measure ``{(omega_m, w_m)}_{m=1}^M`` with
    learnable ARD frequency-scaling hyperparameters ``theta`` (length ``D``):

        ``r(d) = sum_{m=1}^M w_tilde_m * prod_{p=1}^D cos(2 * pi * theta_p * omega_{m,p} * d_p)``,

    where ``w_tilde_m = w_m / sum_k w_k >= 0``. Guaranteed positive semidefinite
    in every dimension ``D >= 1`` by Bochner's theorem, with ``r(0) = 1`` and
    ``r(d) in [-1, 1]``.

    Use :meth:`from_spectral_density` to construct a Gauss-Legendre quadrature
    approximation directly from any non-negative spectral density ``S(omega)``
    (e.g., Gaussian, Student-t / general Matern-nu, boxcar, von Karman, or
    empirical periodograms).
    """

    def __init__(self, frequencies, weights, theta=None):
        freq = np.asarray(frequencies, dtype=float)
        if freq.ndim == 1:
            freq = freq.reshape(-1, 1)
        if freq.ndim != 2 or freq.shape[0] < 1 or freq.shape[1] < 1:
            raise ValueError(
                f"BochnerKernel frequencies must have shape (M, D) with M, D >= 1, got {freq.shape}."
            )
        if not np.all(np.isfinite(freq)):
            raise ValueError("BochnerKernel frequencies must be finite.")

        w = np.asarray(weights, dtype=float).ravel()
        if w.size != freq.shape[0]:
            raise ValueError(
                f"BochnerKernel weights length ({w.size}) must match number of frequencies ({freq.shape[0]})."
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0.0):
            raise ValueError("BochnerKernel weights must be finite and non-negative.")
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError("BochnerKernel weights must have strictly positive sum.")

        # Drop exact-zero weight nodes to save evaluation work
        nz = w > 0.0
        self.frequencies = np.ascontiguousarray(freq[nz], dtype=float)
        self.weights = np.ascontiguousarray(w[nz], dtype=float)
        self._w_norm = self.weights / float(np.sum(self.weights))
        self.n_dims = int(self.frequencies.shape[1])

        if theta is None:
            theta_arr = np.ones(self.n_dims, dtype=float)
        else:
            theta_arr = np.asarray(theta, dtype=float).ravel()
            if theta_arr.size != self.n_dims:
                raise ValueError(
                    f"BochnerKernel theta length ({theta_arr.size}) must equal n_dims ({self.n_dims})."
                )
        super().__init__(theta_arr)

    @property
    def normalized_weights(self):
        """Return normalized quadrature spectral weights summing to 1."""
        return self._w_norm.copy()

    def __eq__(self, k):
        return (
            type(self) is type(k)
            and np.array_equal(self.theta, k.theta)
            and np.array_equal(self.frequencies, k.frequencies)
            and np.array_equal(self.weights, k.weights)
        )

    @classmethod
    def from_spectral_density(
        cls, spectral_density, omega_max, n_quad=32, n_dims=1, theta=None
    ):
        """Build a BochnerKernel via Gauss-Legendre quadrature on ``[0, omega_max]^D``.

        Parameters
        ----------
        spectral_density : callable
            Non-negative spectral density ``S(omega)`` accepting an array of shape
            ``(M, n_dims)`` (frequencies in cycles per unit input) and returning
            an array of length ``M``.
        omega_max : float or sequence of float
            Upper frequency integration cutoff(s) ``> 0`` per dimension.
        n_quad : int or sequence of int, optional
            Number of Gauss-Legendre quadrature nodes per dimension (default ``32``).
        n_dims : int, optional
            Input dimensionality ``D`` (default ``1``).
        theta : array-like, optional
            Initial ARD frequency scaling vector of length ``D`` (defaults to ones).
        """
        if not callable(spectral_density):
            raise TypeError("spectral_density must be callable.")
        if isinstance(n_dims, (bool, np.bool_)) or int(n_dims) < 1:
            raise ValueError(f"n_dims must be an integer >= 1, got {n_dims!r}.")
        d_dim = int(n_dims)

        if np.ndim(omega_max) == 0:
            hi = np.full(d_dim, float(omega_max), dtype=float)
        else:
            hi = np.asarray(omega_max, dtype=float).ravel()
            if hi.size != d_dim:
                raise ValueError(
                    f"omega_max must be a scalar or have length n_dims={d_dim}, got {hi.size}."
                )
        if not np.all(np.isfinite(hi)) or np.any(hi <= 0.0):
            raise ValueError("omega_max must be finite and strictly positive.")

        if np.ndim(n_quad) == 0:
            if isinstance(n_quad, (bool, np.bool_)) or int(n_quad) < 1:
                raise ValueError(f"n_quad must be >= 1, got {n_quad!r}.")
            nq = [int(n_quad)] * d_dim
        else:
            nq_raw = list(n_quad)
            if len(nq_raw) != d_dim or any(
                isinstance(v, (bool, np.bool_)) or int(v) < 1 for v in nq_raw
            ):
                raise ValueError(
                    f"n_quad must be an integer >= 1 or sequence of length {d_dim}."
                )
            nq = [int(v) for v in nq_raw]

        total_nodes = int(np.prod(nq))
        if total_nodes > 20000:
            raise ValueError(
                f"Tensor-product quadrature grid has {total_nodes} nodes (> 20000). "
                "Reduce n_quad or construct BochnerKernel directly with QMC/Monte Carlo frequencies."
            )

        if len(set(nq)) == 1:
            bounds = np.vstack([np.zeros(d_dim, dtype=float), hi])
            freqs, raw_w = gauss_legendre_grid(bounds, nq[0])
            quad_w = raw_w.ravel() * float(np.prod(0.5 * hi))
        else:
            nodes_1d = []
            weights_1d = []
            for p in range(d_dim):
                xi, wi = np.polynomial.legendre.leggauss(nq[p])
                # Map [-1, 1] -> [0, hi[p]]
                nodes_1d.append(0.5 * hi[p] * (xi + 1.0))
                weights_1d.append(0.5 * hi[p] * wi)

            mesh_f = np.meshgrid(*nodes_1d, indexing="ij")
            freqs = np.column_stack([g.ravel() for g in mesh_f])
            mesh_w = np.meshgrid(*weights_1d, indexing="ij")
            quad_w = np.ones(total_nodes, dtype=float)
            for gw in mesh_w:
                quad_w *= gw.ravel()

        dens = np.asarray(spectral_density(freqs), dtype=float).ravel()
        if dens.size != total_nodes:
            raise ValueError(
                f"spectral_density returned {dens.size} values for {total_nodes} quadrature nodes."
            )
        if not np.all(np.isfinite(dens)) or np.any(dens < 0.0):
            raise ValueError(
                "spectral_density must return finite, non-negative values."
            )

        weights = quad_w * dens
        return cls(frequencies=freqs, weights=weights, theta=theta)

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, d_dim = d.shape
        if d_dim != self.n_dims:
            raise ValueError(
                f"BochnerKernel was configured for n_dims={self.n_dims}, "
                f"but received lag array with {d_dim} columns."
            )
        theta = np.asarray(self.theta, dtype=float).ravel()
        if theta.size != d_dim:
            raise ValueError(
                f"BochnerKernel theta length ({theta.size}) must equal n_dims ({d_dim})."
            )
        if grad_ind is not None and not (0 <= grad_ind < d_dim):
            raise IndexError(
                f"grad_ind={grad_ind} out of bounds for BochnerKernel with {d_dim} dimensions."
            )
        if hess_ind is not None and not (0 <= hess_ind < d_dim):
            raise IndexError(
                f"hess_ind={hess_ind} out of bounds for BochnerKernel with {d_dim} dimensions."
            )

        n_freq = self.frequencies.shape[0]
        two_pi = 2.0 * np.pi
        w_norm = self._w_norm
        freq = self.frequencies
        scaled_freq = freq * theta[None, :]  # (M, D)

        # Keep temporary (chunk, M, D) arrays bounded in memory
        nb_limit = max(1, min(int(1e4), int(1e6) // max(n_freq * d_dim, 1)))
        out = np.empty((n_rows, 1), dtype=float)
        dr = (
            np.empty((n_rows, d_dim), dtype=float)
            if (derivative_params is not None and grad_ind is None)
            else None
        )
        dx = (
            np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            if dr is not None
            else None
        )

        for start in range(0, n_rows, nb_limit):
            end = min(start + nb_limit, n_rows)
            d_blk = d[start:end]
            arg = two_pi * d_blk[:, None, :] * scaled_freq[None, :, :]  # (B, M, D)
            cos_f = np.cos(arg)

            if grad_ind is not None:
                if hess_ind is None:
                    p_excl = SpectralMixture._prod_except(cos_f, {grad_ind})[..., 0]
                    term = (
                        -two_pi
                        * d_blk[:, None, grad_ind]
                        * freq[None, :, grad_ind]
                        * np.sin(arg[:, :, grad_ind])
                        * p_excl
                    )
                    out[start:end, 0] = term @ w_norm
                elif grad_ind == hess_ind:
                    c_mat = np.prod(cos_f, axis=2)  # (B, M)
                    term = (
                        -(two_pi**2)
                        * (d_blk[:, None, grad_ind] ** 2)
                        * (freq[None, :, grad_ind] ** 2)
                        * c_mat
                    )
                    out[start:end, 0] = term @ w_norm
                else:
                    p_excl = SpectralMixture._prod_except(cos_f, {grad_ind, hess_ind})[
                        ..., 0
                    ]
                    term = (
                        (two_pi**2)
                        * d_blk[:, None, grad_ind]
                        * d_blk[:, None, hess_ind]
                        * freq[None, :, grad_ind]
                        * freq[None, :, hess_ind]
                        * np.sin(arg[:, :, grad_ind])
                        * np.sin(arg[:, :, hess_ind])
                        * p_excl
                    )
                    out[start:end, 0] = term @ w_norm
            else:
                c_mat = np.prod(cos_f, axis=2)
                out[start:end, 0] = c_mat @ w_norm
                if dr is not None:
                    dx_blk = dx[start:end]
                    arg_x = two_pi * dx_blk[:, None, :] * scaled_freq[None, :, :]
                    cos_x = np.cos(arg_x)
                    dg_x = -two_pi * scaled_freq[None, :, :] * np.sin(arg_x)
                    p_excl = SpectralMixture._all_prod_except(cos_x)
                    dr[start:end] = np.sum(
                        w_norm[None, :, None] * dg_x * p_excl, axis=1
                    )

        if dr is not None:
            return out, dr
        return out


class SquarSinExp(Kernel):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        theta = self.theta
        r = np.zeros((d.shape[0], 1))
        # Construct/split the correlation matrix
        i, nb_limit = 0, int(1e4)
        while i * nb_limit <= d.shape[0]:
            theta_array = theta.reshape(1, len(theta))
            r[i * nb_limit : (i + 1) * nb_limit, 0] = np.exp(
                -np.sum(
                    np.atleast_2d(theta_array[0][0 : int(len(theta) / 2)])
                    * np.sin(
                        np.atleast_2d(
                            theta_array[0][int(len(theta) / 2) : int(len(theta))]
                        )
                        * d[i * nb_limit : (i + 1) * nb_limit, :]
                    )
                    ** 2,
                    axis=1,
                )
            )
            i += 1
        kernel = r.copy()

        i = 0
        if grad_ind is not None:
            cut = int(len(theta) / 2)
            if (
                hess_ind is not None and grad_ind >= cut and hess_ind < cut
            ):  # trick to use the symetry of the hessian when the hessian is asked
                grad_ind, hess_ind = hess_ind, grad_ind

            if grad_ind < cut:
                grad_ind2 = cut + grad_ind
                while i * nb_limit <= d.shape[0]:
                    r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                        -(
                            np.sin(
                                theta_array[0][grad_ind2]
                                * d[i * nb_limit : (i + 1) * nb_limit, grad_ind]
                            )
                            ** 2
                        )
                        * r[i * nb_limit : (i + 1) * nb_limit, 0]
                    )
                    i += 1
            else:
                hess_ind2 = grad_ind - cut
                while i * nb_limit <= d.shape[0]:
                    r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                        -theta_array[0][hess_ind2]
                        * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                        * np.sin(
                            2
                            * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                            * theta_array[0][grad_ind]
                        )
                        * r[i * nb_limit : (i + 1) * nb_limit, 0]
                    )
                    i += 1

        i = 0
        if hess_ind is not None:
            cut = int(len(theta) / 2)
            if grad_ind < cut and hess_ind < cut:
                hess_ind2 = cut + hess_ind
                while i * nb_limit <= d.shape[0]:
                    r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                        -(
                            np.sin(
                                theta_array[0][hess_ind2]
                                * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                            )
                            ** 2
                        )
                        * r[i * nb_limit : (i + 1) * nb_limit, 0]
                    )
                    i += 1
            elif grad_ind >= cut and hess_ind >= cut:
                hess_ind2 = hess_ind - cut
                if grad_ind == hess_ind:
                    while i * nb_limit <= d.shape[0]:
                        r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                            -2
                            * theta_array[0][hess_ind2]
                            * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2] ** 2
                            * np.cos(
                                2
                                * theta_array[0][grad_ind]
                                * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                            )
                            * kernel[i * nb_limit : (i + 1) * nb_limit, 0]
                            - theta_array[0][hess_ind2]
                            * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                            * np.sin(
                                2
                                * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                                * theta_array[0][hess_ind]
                            )
                            * r[i * nb_limit : (i + 1) * nb_limit, 0]
                        )
                        i += 1
                else:
                    while i * nb_limit <= d.shape[0]:
                        r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                            -theta_array[0][hess_ind2]
                            * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                            * np.sin(
                                2
                                * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                                * theta_array[0][hess_ind]
                            )
                            * r[i * nb_limit : (i + 1) * nb_limit, 0]
                        )
                        i += 1
            elif grad_ind < cut and hess_ind >= cut:
                hess_ind2 = hess_ind - cut
                while i * nb_limit <= d.shape[0]:
                    r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                        -theta_array[0][hess_ind2]
                        * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                        * np.sin(
                            2
                            * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                            * theta_array[0][hess_ind]
                        )
                        * r[i * nb_limit : (i + 1) * nb_limit, 0]
                    )
                    if hess_ind2 == grad_ind:
                        r[i * nb_limit : (i + 1) * nb_limit, 0] += (
                            -d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                            * np.sin(
                                2
                                * d[i * nb_limit : (i + 1) * nb_limit, hess_ind2]
                                * theta_array[0][hess_ind]
                            )
                            * kernel[i * nb_limit : (i + 1) * nb_limit, 0]
                        )

                    i += 1
            i = 0

        if derivative_params is not None:
            cut = int(len(theta) / 2)
            dx = derivative_params["dx"]
            dr = np.empty(dx.shape)
            for j in range(dx.shape[0]):
                for k in range(dx.shape[1]):
                    dr[j, k] = (
                        -theta_array[0][k]
                        * theta_array[0][k + cut]
                        * np.sin(2 * theta_array[0][k + cut] * dx[j][k])
                        * kernel[j][0]
                    )
            return r, dr
        return r


class Matern52(Kernel):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        r = np.zeros((d.shape[0], 1))
        n_components = d.shape[1]

        # Construct/split the correlation matrix
        i, nb_limit = 0, int(1e4)
        theta = self.theta
        while i * nb_limit <= d.shape[0]:
            ll = (
                theta.reshape(1, n_components) * d[i * nb_limit : (i + 1) * nb_limit, :]
            )
            r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                1.0 + np.sqrt(5.0) * ll + 5.0 / 3.0 * ll**2.0
            ).prod(axis=1) * np.exp(-np.sqrt(5.0) * (ll.sum(axis=1)))
            i += 1
        i = 0

        M52 = r.copy()

        if grad_ind is not None:
            theta_r = theta.reshape(1, n_components)
            while i * nb_limit <= d.shape[0]:
                fact_1 = (
                    np.sqrt(5) * d[i * nb_limit : (i + 1) * nb_limit, grad_ind]
                    + 10.0
                    / 3.0
                    * theta_r[0, grad_ind]
                    * d[i * nb_limit : (i + 1) * nb_limit, grad_ind] ** 2.0
                )
                fact_2 = (
                    1.0
                    + np.sqrt(5)
                    * theta_r[0, grad_ind]
                    * d[i * nb_limit : (i + 1) * nb_limit, grad_ind]
                    + 5.0
                    / 3.0
                    * (theta_r[0, grad_ind] ** 2)
                    * (d[i * nb_limit : (i + 1) * nb_limit, grad_ind] ** 2)
                )
                fact_3 = np.sqrt(5) * d[i * nb_limit : (i + 1) * nb_limit, grad_ind]

                r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                    fact_1 / fact_2 - fact_3
                ) * r[i * nb_limit : (i + 1) * nb_limit, 0]
                i += 1
        i = 0

        if hess_ind is not None:
            while i * nb_limit <= d.shape[0]:
                fact_1 = (
                    np.sqrt(5) * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                    + 10.0
                    / 3.0
                    * theta_r[0, hess_ind]
                    * d[i * nb_limit : (i + 1) * nb_limit, hess_ind] ** 2.0
                )
                fact_2 = (
                    1.0
                    + np.sqrt(5)
                    * theta_r[0, hess_ind]
                    * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                    + 5.0
                    / 3.0
                    * (theta_r[0, hess_ind] ** 2)
                    * (d[i * nb_limit : (i + 1) * nb_limit, hess_ind] ** 2)
                )
                fact_3 = np.sqrt(5) * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]

                r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                    fact_1 / fact_2 - fact_3
                ) * r[i * nb_limit : (i + 1) * nb_limit, 0]

                if hess_ind == grad_ind:
                    fact_4 = (
                        10.0
                        / 3.0
                        * d[i * nb_limit : (i + 1) * nb_limit, hess_ind] ** 2.0
                        * fact_2
                    )
                    r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                        (fact_4 - fact_1**2) / (fact_2) ** 2
                    ) * M52[i * nb_limit : (i + 1) * nb_limit, 0] + r[
                        i * nb_limit : (i + 1) * nb_limit, 0
                    ]

                i += 1
        if derivative_params is not None:
            dx = derivative_params["dx"]

            abs_ = abs(dx)
            sqr = np.square(dx)
            abs_0 = np.dot(abs_, theta)

            dr = np.zeros(dx.shape)

            A = np.zeros((dx.shape[0], 1))
            for i in range(len(abs_0)):
                A[i][0] = np.exp(-np.sqrt(5) * abs_0[i])

            der = np.ones(dx.shape)
            for i in range(len(der)):
                for j in range(n_components):
                    if dx[i][j] < 0:
                        der[i][j] = -1

            dB = np.zeros((dx.shape[0], n_components))
            for j in range(dx.shape[0]):
                for k in range(n_components):
                    coef = 1
                    for ll in range(n_components):
                        if ll != k:
                            coef = coef * (
                                1
                                + np.sqrt(5) * abs_[j][ll] * theta[ll]
                                + (5.0 / 3) * sqr[j][ll] * theta[ll] ** 2
                            )
                    dB[j][k] = (
                        np.sqrt(5) * theta[k] * der[j][k]
                        + 2 * (5.0 / 3) * der[j][k] * abs_[j][k] * theta[k] ** 2
                    ) * coef

            for j in range(dx.shape[0]):
                for k in range(n_components):
                    dr[j][k] = (
                        -np.sqrt(5) * theta[k] * der[j][k] * r[j] + A[j][0] * dB[j][k]
                    ).item()

            return r, dr

        return r


class Matern32(Kernel):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        r = np.zeros((d.shape[0], 1))
        n_components = d.shape[1]
        theta = self.theta
        # Construct/split the correlation matrix
        i, nb_limit = 0, int(1e4)

        theta_r = theta.reshape(1, n_components)

        while i * nb_limit <= d.shape[0]:
            ll = theta_r * d[i * nb_limit : (i + 1) * nb_limit, :]
            r[i * nb_limit : (i + 1) * nb_limit, 0] = (1.0 + np.sqrt(3.0) * ll).prod(
                axis=1
            ) * np.exp(-np.sqrt(3.0) * (ll.sum(axis=1)))
            i += 1
        i = 0

        M32 = r.copy()

        if grad_ind is not None:
            while i * nb_limit <= d.shape[0]:
                fact_1 = (
                    1.0
                    / (
                        1.0
                        + np.sqrt(3.0)
                        * theta_r[0, grad_ind]
                        * d[i * nb_limit : (i + 1) * nb_limit, grad_ind]
                    )
                    - 1.0
                )
                r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                    fact_1
                    * r[i * nb_limit : (i + 1) * nb_limit, 0]
                    * np.sqrt(3.0)
                    * d[i * nb_limit : (i + 1) * nb_limit, grad_ind]
                )

                i += 1
            i = 0

        if hess_ind is not None:
            while i * nb_limit <= d.shape[0]:
                fact_2 = (
                    1.0
                    / (
                        1.0
                        + np.sqrt(3.0)
                        * theta_r[0, hess_ind]
                        * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                    )
                    - 1.0
                )
                r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                    r[i * nb_limit : (i + 1) * nb_limit, 0]
                    * fact_2
                    * np.sqrt(3.0)
                    * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                )
                if grad_ind == hess_ind:
                    fact_3 = (
                        3.0 * d[i * nb_limit : (i + 1) * nb_limit, hess_ind] ** 2.0
                    ) / (
                        1.0
                        + np.sqrt(3.0)
                        * theta_r[0, hess_ind]
                        * d[i * nb_limit : (i + 1) * nb_limit, hess_ind]
                    ) ** 2.0
                    r[i * nb_limit : (i + 1) * nb_limit, 0] = (
                        r[i * nb_limit : (i + 1) * nb_limit, 0]
                        - fact_3 * M32[i * nb_limit : (i + 1) * nb_limit, 0]
                    )
                i += 1
        if derivative_params is not None:
            dx = derivative_params["dx"]

            abs_ = abs(dx)
            abs_0 = np.dot(abs_, theta)
            dr = np.zeros(dx.shape)

            A = np.zeros((dx.shape[0], 1))
            for i in range(len(abs_0)):
                A[i][0] = np.exp(-np.sqrt(3) * abs_0[i])

            der = np.ones(dx.shape)
            for i in range(len(der)):
                for j in range(n_components):
                    if dx[i][j] < 0:
                        der[i][j] = -1

            dB = np.zeros((dx.shape[0], n_components))
            for j in range(dx.shape[0]):
                for k in range(n_components):
                    coef = 1
                    for ll in range(n_components):
                        if ll != k:
                            coef = coef * (1 + np.sqrt(3) * abs_[j][ll] * theta[ll])
                    dB[j][k] = np.sqrt(3) * theta[k] * der[j][k] * coef

            for j in range(dx.shape[0]):
                for k in range(n_components):
                    dr[j][k] = (
                        -np.sqrt(3) * theta[k] * der[j][k] * r[j] + A[j][0] * dB[j][k]
                    ).item()
            return r, dr

        return r


class ActExp(Kernel):
    def __call__(
        self, d, grad_ind=None, hess_ind=None, d_x=None, derivative_params=None
    ):
        r = np.zeros((d.shape[0], 1))
        n_components = d.shape[1]

        if len(self.theta) % n_components != 0:
            raise Exception("Length of theta must be a multiple of n_components")

        n_small_components = len(self.theta) // n_components

        A = np.reshape(self.theta, (n_small_components, n_components)).T

        d_A = d.dot(A)

        # Necessary when working in embeddings space
        if d_x is not None:
            d = d_x
            n_components = d.shape[1]

        r[:, 0] = np.exp(-(1 / 2) * np.sum(d_A**2.0, axis=1))

        if grad_ind is not None:
            d_grad_ind = grad_ind % n_components
            d_A_grad_ind = grad_ind // n_components

            if hess_ind is None:
                r[:, 0] = -d[:, d_grad_ind] * d_A[:, d_A_grad_ind] * r[:, 0]

            elif hess_ind is not None:
                d_hess_ind = hess_ind % n_components
                d_A_hess_ind = hess_ind // n_components
                fact = -d_A[:, d_A_grad_ind] * d_A[:, d_A_hess_ind]
                if d_A_hess_ind == d_A_grad_ind:
                    fact = 1 + fact
                r[:, 0] = -d[:, d_grad_ind] * d[:, d_hess_ind] * fact * r[:, 0]

        if derivative_params is not None:
            raise ValueError("Jacobians are not available for this correlation kernel")
        return r


class Constant(Kernel):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n_rows = d.shape[0]
        if grad_ind is not None:
            if hess_ind is not None:
                return np.zeros((n_rows, 1), dtype=float)
            return np.ones((n_rows, 1), dtype=float)
        r = np.full((n_rows, 1), float(self.theta[0]), dtype=float)
        if derivative_params is not None:
            dx = np.atleast_2d(derivative_params["dx"])
            return r, np.zeros_like(dx, dtype=float)
        return r


class _Constant(Kernel):
    """Fixed scalar kernel used for constant rescaling without free parameters."""

    def __init__(self, param):
        self.theta = np.array([], dtype=float)
        self.param = np.atleast_1d(np.asarray(param, dtype=float))

    def __eq__(self, k):
        return type(self) is type(k) and np.array_equal(self.param, k.param)

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n_rows = d.shape[0]
        if grad_ind is not None:
            return np.zeros((n_rows, 1), dtype=float)
        r = np.full((n_rows, 1), float(self.param[0]), dtype=float)
        if derivative_params is not None:
            dx = np.atleast_2d(derivative_params["dx"])
            return r, np.zeros_like(dx, dtype=float)
        return r


class Operator(Kernel):
    def __init__(self, corr1, corr2):
        self.corr1 = corr1
        self.corr2 = corr2
        self.nbaddition = 0  # kept for backward compatibility

    def __eq__(self, k):
        return type(self) is type(k) and self.corr1 == k.corr1 and self.corr2 == k.corr2

    @property
    def theta(self):
        return np.append(self.corr1.theta, self.corr2.theta)

    @theta.setter
    def theta(self, theta):
        theta = np.asarray(theta, dtype=float).ravel()
        n = np.asarray(self.corr1.theta, dtype=float).ravel().shape[0]
        self.corr1.theta = theta[:n]
        self.corr2.theta = theta[n:]


class Sum(Operator):
    def __init__(self, corr1, corr2):
        super().__init__(corr1, corr2)
        if isinstance(corr1, Operator):
            if isinstance(corr2, Operator):
                self.nbaddition = 1 + corr1.nbaddition + corr2.nbaddition
            else:
                self.nbaddition = 1 + corr1.nbaddition
        elif isinstance(corr2, Operator):
            self.nbaddition = 1 + corr2.nbaddition
        else:
            self.nbaddition = 1

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n_theta1 = self.corr1.theta.shape[0]

        if grad_ind is not None:
            if hess_ind is not None:
                if grad_ind < n_theta1 and hess_ind < n_theta1:
                    return self.corr1(d, grad_ind, hess_ind)
                if grad_ind >= n_theta1 and hess_ind >= n_theta1:
                    return self.corr2(d, grad_ind - n_theta1, hess_ind - n_theta1)
                return np.zeros((d.shape[0], 1), dtype=float)
            if grad_ind < n_theta1:
                return self.corr1(d, grad_ind)
            return self.corr2(d, grad_ind - n_theta1)

        if derivative_params is not None:
            r1, dr1 = self.corr1(d, derivative_params=derivative_params)
            r2, dr2 = self.corr2(d, derivative_params=derivative_params)
            r1 = np.asarray(r1, dtype=float).reshape(-1, 1)
            r2 = np.asarray(r2, dtype=float).reshape(-1, 1)
            return r1 + r2, dr1 + dr2

        return self.corr1(d) + self.corr2(d)


class Product(Operator):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n_theta1 = self.corr1.theta.shape[0]
        if grad_ind is not None:
            if hess_ind is not None:
                if grad_ind < n_theta1:
                    if hess_ind < n_theta1:
                        return self.corr1(d, grad_ind, hess_ind) * self.corr2(d)
                    return self.corr1(d, grad_ind) * self.corr2(d, hess_ind - n_theta1)
                if hess_ind < n_theta1:
                    return self.corr1(d, hess_ind) * self.corr2(d, grad_ind - n_theta1)
                return self.corr1(d) * self.corr2(
                    d, grad_ind - n_theta1, hess_ind - n_theta1
                )
            if grad_ind < n_theta1:
                return self.corr1(d, grad_ind) * self.corr2(d)
            return self.corr1(d) * self.corr2(d, grad_ind - n_theta1)

        if derivative_params is not None:
            r1, dr1 = self.corr1(d, derivative_params=derivative_params)
            r2, dr2 = self.corr2(d, derivative_params=derivative_params)
            r1 = np.asarray(r1, dtype=float).reshape(-1, 1)
            r2 = np.asarray(r2, dtype=float).reshape(-1, 1)
            return r1 * r2, dr1 * r2 + r1 * dr2

        return self.corr1(d) * self.corr2(d)


def _needs_normalization(corr):
    """Return True if a kernel expression may have corr(0) != 1."""
    if isinstance(corr, (Sum, Constant, _Constant)):
        return True
    if isinstance(corr, Product):
        return _needs_normalization(corr.corr1) or _needs_normalization(corr.corr2)
    if isinstance(corr, DimKernel):
        return _needs_normalization(corr.base_kernel)
    return False


class NormalizedKernel(Kernel):
    """Renormalize any composite positive-at-zero kernel to a valid correlation kernel in [-1, 1].

    Computes ``R(d) = corr(d) / corr(0)``, guaranteeing ``R(0) = 1`` and ``R(d) in [-1, 1]``
    for arbitrary additive/multiplicative compositions such as ``(k1 + k2) * (k3 + k4)``
    or ``Constant(w1) * k1 * k2 + Constant(w2) * k1 + Constant(w3) * k3``, with exact
    quotient-rule gradients, Hessians, and spatial derivatives.

    Values of ``corr(0)`` and its derivatives are cached while ``corr.theta`` is unchanged.
    """

    def __init__(self, corr):
        if not isinstance(corr, Kernel):
            raise TypeError(
                f"NormalizedKernel expects a Kernel instance, got {type(corr)}."
            )
        self.corr = corr
        self.nbaddition = 0
        self._cached_theta = None
        self._cached_zero_dims = None
        self._zero_cache = {}

    def __eq__(self, k):
        return type(self) is type(k) and self.corr == k.corr

    @property
    def theta(self):
        return self.corr.theta

    @theta.setter
    def theta(self, theta):
        self.corr.theta = np.asarray(theta, dtype=float).ravel()
        self._cached_theta = None
        self._zero_cache = {}

    def _get_zero_val(self, n_dims, grad_ind=None, hess_ind=None):
        cur_theta = np.asarray(self.corr.theta, dtype=float).ravel()
        if (
            self._cached_theta is None
            or self._cached_zero_dims != n_dims
            or not np.array_equal(self._cached_theta, cur_theta)
        ):
            self._cached_theta = cur_theta.copy()
            self._cached_zero_dims = n_dims
            self._zero_cache = {}
        key = (grad_ind, hess_ind)
        if key not in self._zero_cache:
            zero = np.zeros((1, n_dims), dtype=float)
            self._zero_cache[key] = float(
                np.asarray(
                    self.corr(zero, grad_ind=grad_ind, hess_ind=hess_ind),
                    dtype=float,
                ).ravel()[0]
            )
        return self._zero_cache[key]

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(d)
        n_dims = d.shape[1]
        z = self._get_zero_val(n_dims)
        if z <= 0.0:
            raise ValueError(
                f"NormalizedKernel requires corr(0) > 0 for correlation scaling, got {z}."
            )

        if grad_ind is not None:
            zi = self._get_zero_val(n_dims, grad_ind=grad_ind)
            if hess_ind is None:
                fi = np.asarray(self.corr(d, grad_ind), dtype=float).reshape(-1, 1)
                if zi == 0.0:
                    return fi / z
                r = np.asarray(self.corr(d), dtype=float).reshape(-1, 1) / z
                return (fi - r * zi) / z

            zj = self._get_zero_val(n_dims, grad_ind=hess_ind)
            zij = self._get_zero_val(n_dims, grad_ind=grad_ind, hess_ind=hess_ind)
            fij = np.asarray(self.corr(d, grad_ind, hess_ind), dtype=float).reshape(
                -1, 1
            )
            if zi == 0.0 and zj == 0.0 and zij == 0.0:
                return fij / z

            r = np.asarray(self.corr(d), dtype=float).reshape(-1, 1) / z
            fi = np.asarray(self.corr(d, grad_ind), dtype=float).reshape(-1, 1)
            fj = np.asarray(self.corr(d, hess_ind), dtype=float).reshape(-1, 1)
            ri = (fi - r * zi) / z
            rj = (fj - r * zj) / z
            return (fij - r * zij - ri * zj - rj * zi) / z

        if derivative_params is not None:
            r, dr = self.corr(d, derivative_params=derivative_params)
            r = np.asarray(r, dtype=float).reshape(-1, 1)
            return r / z, dr / z

        return np.asarray(self.corr(d), dtype=float).reshape(-1, 1) / z


class WeightedSum(Kernel):
    """Identifiable convex-weighted combination of correlation kernel branches in [-1, 1].

    Computes:
        ``R(d) = (B_1(d) + sum_{j=2}^M w_j * B_j(d)) / (1 + sum_{j=2}^M w_j)``,
    fixing ``w_1 = 1`` to eliminate global scale invariance (leaving exactly ``M - 1`` free
    branch-weight ratios jointly optimized with branch hyperparameters).

    Additive or constant-scaled operator branches (such as ``k1 + k2`` or
    ``(k1 + k2) * (k3 + k4)``) are automatically wrapped in ``NormalizedKernel`` so that
    each branch satisfies ``B_j(0) = 1``. Custom leaf ``Kernel`` subclasses passed as
    branches must satisfy ``B_j(0) = 1`` and be positive semidefinite for ``R`` to remain
    a valid correlation kernel in ``[-1, 1]``. Note that ``KRG`` shares ``theta_bounds``
    across free weight ratios ``w_j / w_1`` and branch hyperparameters.
    """

    def __init__(self, branches, weights=None):
        if not branches:
            raise ValueError("WeightedSum requires at least one branch kernel.")
        normalized_branches = []
        for b in branches:
            if not isinstance(b, Kernel):
                raise TypeError(
                    f"All WeightedSum branches must be Kernel instances, got {type(b)}."
                )
            normalized_branches.append(
                NormalizedKernel(b) if _needs_normalization(b) else b
            )
        self.branches = normalized_branches
        self._branch_sizes = [
            int(np.asarray(b.theta, dtype=float).ravel().size) for b in self.branches
        ]
        m = len(self.branches)
        if weights is None:
            self._free_weights = np.ones(max(m - 1, 0), dtype=float)
        else:
            w_arr = np.asarray(weights, dtype=float).ravel()
            if w_arr.size != m:
                raise ValueError(f"Expected {m} weights, got {w_arr.size}.")
            if np.any(w_arr <= 0.0) or not np.all(np.isfinite(w_arr)):
                raise ValueError(
                    "WeightedSum requires finite, strictly positive weights."
                )
            self._free_weights = (
                (w_arr[1:] / w_arr[0]) if m > 1 else np.empty(0, dtype=float)
            )
        self.nbaddition = 0

    def __eq__(self, k):
        return (
            type(self) is type(k)
            and np.array_equal(self._free_weights, k._free_weights)
            and len(self.branches) == len(k.branches)
            and all(b1 == b2 for b1, b2 in zip(self.branches, k.branches))
        )

    @property
    def theta(self):
        parts = []
        if self._free_weights.size > 0:
            parts.append(self._free_weights)
        parts.extend(np.asarray(b.theta, dtype=float).ravel() for b in self.branches)
        return np.concatenate(parts) if parts else np.empty(0, dtype=float)

    @theta.setter
    def theta(self, values):
        arr = np.asarray(values, dtype=float).ravel()
        n_free = max(len(self.branches) - 1, 0)
        expected = n_free + sum(self._branch_sizes)
        if arr.size != expected:
            raise ValueError(
                f"Expected theta of size {expected} for WeightedSum, got {arr.size}."
            )
        if n_free > 0:
            self._free_weights = np.maximum(arr[:n_free], 1e-12)
        offset = n_free
        for branch, sz in zip(self.branches, self._branch_sizes):
            branch.theta = arr[offset : offset + sz]
            offset += sz

    @property
    def normalized_weights(self):
        """Return normalized convex branch weights ``w_tilde`` summing to 1."""
        if len(self.branches) == 1:
            return np.array([1.0], dtype=float)
        raw = np.concatenate([[1.0], np.maximum(self._free_weights, 1e-12)])
        return raw / float(np.sum(raw))

    def branch_values(self, d):
        """Evaluate each weighted branch ``w_tilde_j * B_j(d)`` individually."""
        w_norm = self.normalized_weights
        return [
            wj * np.atleast_2d(branch(d)).reshape(-1, 1)
            for wj, branch in zip(w_norm, self.branches)
        ]

    def _decode_param(self, idx):
        n_free = max(len(self.branches) - 1, 0)
        if idx < n_free:
            # Free weight corresponds to branch index (idx + 1) since w_0 = 1 is fixed
            return ("w", idx + 1, -1)
        rem = idx - n_free
        for bi, sz in enumerate(self._branch_sizes):
            if rem < sz:
                return ("b", bi, rem)
            rem -= sz
        raise IndexError(f"Parameter index {idx} out of range for WeightedSum.")

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(d)
        raw_w = (
            np.array([1.0], dtype=float)
            if len(self.branches) == 1
            else np.concatenate([[1.0], np.maximum(self._free_weights, 1e-12)])
        )
        w_sum = float(np.sum(raw_w))
        w_norm = raw_w / w_sum

        if grad_ind is not None:
            k1, b1, l1 = self._decode_param(grad_ind)
            if hess_ind is None:
                if k1 == "w":
                    b_vals = [
                        np.atleast_2d(br(d)).reshape(-1, 1) for br in self.branches
                    ]
                    r = np.zeros((d.shape[0], 1), dtype=float)
                    for wj, bv in zip(w_norm, b_vals):
                        r += wj * bv
                    return (b_vals[b1] - r) / w_sum
                return w_norm[b1] * np.atleast_2d(self.branches[b1](d, l1)).reshape(
                    -1, 1
                )

            k2, b2, l2 = self._decode_param(hess_ind)
            if k1 == "w" and k2 == "w":
                b_vals = [np.atleast_2d(br(d)).reshape(-1, 1) for br in self.branches]
                r = np.zeros((d.shape[0], 1), dtype=float)
                for wj, bv in zip(w_norm, b_vals):
                    r += wj * bv
                return (2.0 * r - b_vals[b1] - b_vals[b2]) / (w_sum**2)
            if k1 == "w" and k2 == "b":
                delta = 1.0 if b1 == b2 else 0.0
                db = np.atleast_2d(self.branches[b2](d, l2)).reshape(-1, 1)
                return ((delta - w_norm[b2]) / w_sum) * db
            if k1 == "b" and k2 == "w":
                delta = 1.0 if b1 == b2 else 0.0
                db = np.atleast_2d(self.branches[b1](d, l1)).reshape(-1, 1)
                return ((delta - w_norm[b1]) / w_sum) * db
            if b1 != b2:
                return np.zeros((d.shape[0], 1), dtype=float)
            return w_norm[b1] * np.atleast_2d(self.branches[b1](d, l1, l2)).reshape(
                -1, 1
            )

        if derivative_params is not None:
            r_acc = None
            dr_acc = None
            for wj, br in zip(w_norm, self.branches):
                rj, drj = br(d, derivative_params=derivative_params)
                rj = np.asarray(rj, dtype=float).reshape(-1, 1)
                r_acc = wj * rj if r_acc is None else r_acc + wj * rj
                dr_acc = wj * drj if dr_acc is None else dr_acc + wj * drj
            return r_acc, dr_acc

        r_acc = np.zeros((d.shape[0], 1), dtype=float)
        for weighted_val in self.branch_values(d):
            r_acc += weighted_val
        return r_acc


class DimKernel(Kernel):
    """Apply an SMT correlation kernel to a selected subset of input dimensions.

    Enables building arbitrary functional ANOVA interactions such as
    ``WeightedSum([DimKernel(k1, 0) * DimKernel(k2, 1), DimKernel(k1, 0), DimKernel(k3, 2)])``
    while preserving unit diagonal, [-1, 1] bounds, and exact analytic derivatives.
    """

    def __init__(self, base_kernel, dims):
        if not isinstance(base_kernel, Kernel):
            raise TypeError(
                f"DimKernel expects a Kernel instance, got {type(base_kernel)}."
            )
        self.base_kernel = base_kernel
        self.dims = (
            (int(dims),)
            if isinstance(dims, (int, np.integer))
            else tuple(int(i) for i in dims)
        )
        if not self.dims:
            raise ValueError("DimKernel requires at least one dimension index.")
        if any(i < 0 for i in self.dims):
            raise ValueError(
                f"DimKernel dimension indices must be non-negative, got {self.dims}."
            )
        if len(set(self.dims)) != len(self.dims):
            raise ValueError(
                f"DimKernel dimension indices must be unique, got {self.dims}."
            )
        self.nbaddition = 0

    def __eq__(self, k):
        return (
            type(self) is type(k)
            and self.dims == k.dims
            and self.base_kernel == k.base_kernel
        )

    @property
    def theta(self):
        return self.base_kernel.theta

    @theta.setter
    def theta(self, values):
        self.base_kernel.theta = np.asarray(values, dtype=float).ravel()

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(d)
        if max(self.dims) >= d.shape[1]:
            raise IndexError(
                f"DimKernel dims {self.dims} out of bounds for input with {d.shape[1]} dimensions."
            )
        idx = list(self.dims)
        d_sub = np.abs(d[:, idx])

        if grad_ind is not None:
            return self.base_kernel(d_sub, grad_ind=grad_ind, hess_ind=hess_ind)

        if derivative_params is not None:
            sub_params = {}
            for key, val in derivative_params.items():
                arr = np.asarray(val)
                if arr.ndim == 2 and arr.shape[1] == d.shape[1]:
                    sub_params[key] = arr[:, idx]
                else:
                    sub_params[key] = val
            r, dr_sub = self.base_kernel(d_sub, derivative_params=sub_params)
            dr_full = np.zeros((d.shape[0], d.shape[1]), dtype=float)
            dr_full[:, idx] = dr_sub
            return r, dr_full

        return self.base_kernel(d_sub)


def ANOVAKernel(n_dims, max_order=2, base_factory=None, weights=None):
    """Construct a renormalized additive/interaction correlation kernel in [-1, 1].

    Builds a ``WeightedSum`` of coordinate-sliced ``DimKernel`` main effects and
    product interactions up to ``max_order``, inspired by additive/ANOVA-style
    decompositions (Durrande, Ginsbourger & Roustant, 2012):
        ``R_ANOVA(d) = (sum_p w_p k_p(d_p) + sum_{p<q} w_{pq} k_{pq,1}(d_p) k_{pq,2}(d_q) + ...) / sum(w)``.

    Unlike zero-mean orthogonal ANOVA kernels or shared-lengthscale ``prod_p (1 + k_p)``
    constructions, each branch owns independent hyperparameters and no orthogonality
    constraint is enforced.

    Notes
    -----
    Because each branch has independent hyperparameters, the total parameter count grows
    as ``O(n_dims**max_order)`` (for 1-parameter base kernels with ``max_order=2``:
    14 parameters for ``n_dims=3``, 39 for ``n_dims=5``, 154 for ``n_dims=10``). For
    higher dimensions (``n_dims >= 8``), prefer ``max_order=1`` (purely additive,
    ``2 * n_dims - 1`` parameters) or build a sparse ``WeightedSum`` of selected
    ``DimKernel`` interactions.

    Parameters
    ----------
    n_dims : int
        Input dimensionality ``D``.
    max_order : int, optional
        Maximum interaction order (``1`` for additive-only, ``2`` for main + pairwise).
    base_factory : callable, optional
        Factory ``base_factory(dim) -> Kernel`` for 1D base kernels (defaults to ``Matern52([0.5])``).
    weights : array-like, optional
        Initial positive weights for all generated branches.
    """
    from itertools import combinations

    n_dims = int(n_dims)
    max_order = int(max_order)
    if n_dims < 1:
        raise ValueError(f"n_dims must be >= 1, got {n_dims}.")
    if max_order < 1 or max_order > n_dims:
        raise ValueError(f"max_order must lie in [1, {n_dims}], got {max_order}.")

    make_base = base_factory or (lambda dim: Matern52([0.5]))
    branches = []
    for order in range(1, max_order + 1):
        for subset in combinations(range(n_dims), order):
            branch = DimKernel(make_base(subset[0]), subset[0])
            for dim in subset[1:]:
                branch = branch * DimKernel(make_base(dim), dim)
            branches.append(branch)
    return WeightedSum(branches, weights=weights)
