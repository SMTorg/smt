from abc import ABCMeta, abstractmethod
import warnings

import numpy as np


class Kernel(metaclass=ABCMeta):
    def __init__(self, theta):
        self.theta = np.atleast_1d(theta)

    @property
    def theta(self):
        return self._theta

    @theta.setter
    def theta(self, theta):
        self._theta = np.atleast_1d(theta)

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
            return np.all(self.theta, k.theta)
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
        return np.full((d.shape[0], 1), self.theta)


class _Constant(Kernel):
    """dummy kernel used to normalize the kernel when the Sum operator is used"""

    def __init__(self, param):
        self.theta = np.array([])
        self.param = np.atleast_1d(param)

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        return np.full((d.shape[0], 1), self.param)


class Operator(Kernel):
    def __init__(self, corr1, corr2):
        self.corr1 = corr1
        self.corr2 = corr2
        self.nbaddition = 0  # this parameter is only useful for summation to count the number of addition done.
        # It still has to be defined for every operator in case we do for instance (.+.)*.+.

    @property
    def theta(self):
        return np.append(self.corr1.theta, self.corr2.theta)

    @theta.setter
    def theta(self, theta):
        theta = np.atleast_1d(theta)
        n = np.atleast_1d(self.corr1.theta).shape[0]
        self.corr1.theta = theta[:n]
        self.corr2.theta = theta[n:]


class Sum(Operator):
    def __init__(self, corr1, corr2):
        super().__init__(corr1, corr2)
        if isinstance(corr1, Operator):
            if isinstance(corr2, Operator):
                self.nbaddtion = 1 + corr1.nbaddition + corr2.nbaddition
            else:
                self.nbaddition = 1 + corr1.nbaddition
        elif isinstance(corr2, Operator):
            self.nbaddition = 1 + corr2.nbaddition
        else:
            self.nbaddition = 1

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n_theta1 = self.corr1.theta.shape[0]

        if grad_ind is not None:
            if hess_ind is not None:  # computation of the hessian
                if grad_ind < n_theta1:
                    if hess_ind < n_theta1:
                        r = self.corr1(
                            d, grad_ind, hess_ind, derivative_params=derivative_params
                        ) + self.corr2(
                            d,
                            grad_ind=None,
                            hess_ind=None,
                            derivative_params=derivative_params,
                        )
                    else:
                        r = self.corr1(
                            d,
                            grad_ind,
                            hess_ind=None,
                            derivative_params=derivative_params,
                        ) + self.corr2(
                            d,
                            grad_ind=None,
                            hess_ind=hess_ind - n_theta1,
                            derivative_params=derivative_params,
                        )
                else:
                    if hess_ind < n_theta1:
                        r = self.corr1(
                            d,
                            grad_ind=None,
                            hess_ind=hess_ind,
                            derivative_params=derivative_params,
                        ) + self.corr2(
                            d,
                            grad_ind=grad_ind - n_theta1,
                            hess_ind=None,
                            derivative_params=derivative_params,
                        )
                    else:
                        r = self.corr1(
                            d,
                            grad_ind=None,
                            hess_ind=None,
                            derivative_params=derivative_params,
                        ) + self.corr2(
                            d,
                            grad_ind=grad_ind - n_theta1,
                            hess_ind=hess_ind - n_theta1,
                            derivative_params=derivative_params,
                        )
            else:  # computation of the gradient
                if grad_ind < n_theta1:
                    r = self.corr1(
                        d, grad_ind, hess_ind=None, derivative_params=derivative_params
                    ) + self.corr2(
                        d,
                        grad_ind=None,
                        hess_ind=None,
                        derivative_params=derivative_params,
                    )
                else:
                    r = self.corr1(
                        d,
                        grad_ind=None,
                        hess_ind=None,
                        derivative_params=derivative_params,
                    ) + self.corr2(
                        d,
                        grad_ind - n_theta1,
                        hess_ind=None,
                        derivative_params=derivative_params,
                    )
        else:  # computation of the kernel or computation of the spatial derivatives
            r = self.corr1(d, grad_ind, hess_ind, derivative_params) + self.corr2(
                d, grad_ind, hess_ind, derivative_params
            )
        return r


class Product(Operator):
    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        n_theta1 = self.corr1.theta.shape[0]
        if grad_ind is not None:
            if hess_ind is not None:  # computation of the hessian
                if grad_ind < n_theta1:
                    if hess_ind < n_theta1:
                        r = self.corr1(
                            d, grad_ind, hess_ind, derivative_params
                        ) * self.corr2(d, None, None, derivative_params)
                    else:
                        r = self.corr1(
                            d, grad_ind, None, derivative_params
                        ) * self.corr2(d, hess_ind - n_theta1, None, derivative_params)
                else:
                    if hess_ind < n_theta1:
                        r = self.corr1(
                            d, hess_ind, None, derivative_params
                        ) * self.corr2(d, grad_ind - n_theta1, None, derivative_params)
                    else:
                        r = self.corr1(d, None, None, derivative_params) * self.corr2(
                            d,
                            grad_ind - n_theta1,
                            hess_ind - n_theta1,
                            derivative_params,
                        )
            else:  # computation of the gradient
                if grad_ind < n_theta1:
                    r = self.corr1(d, grad_ind, None, derivative_params) * self.corr2(
                        d, None, None, derivative_params
                    )
                else:
                    r = self.corr1(d, None, None, derivative_params) * self.corr2(
                        d, grad_ind - n_theta1, None, derivative_params
                    )
        else:  # computation of the kernel
            r = self.corr1(d, grad_ind, hess_ind, derivative_params) * self.corr2(
                d, grad_ind, hess_ind, derivative_params
            )
        if derivative_params is not None:  # computation of the spatial derivatives
            return self.corr1(d, grad_ind, hess_ind, derivative_params) * self.corr2(
                d, grad_ind, hess_ind, None
            ) + self.corr1(d, grad_ind, hess_ind, None) * self.corr2(
                d, grad_ind, hess_ind, derivative_params
            )
        return r
