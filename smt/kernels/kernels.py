from abc import ABCMeta, abstractmethod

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
        d = np.atleast_2d(d)
        theta = np.asarray(self.theta, dtype=float).ravel()
        n_components = d.shape[1]
        if theta.size != n_components:
            raise ValueError(
                f"SquarExp theta length ({theta.size}) must equal input dimension ({n_components})."
            )

        d_sq = d**2
        r = np.exp(
            -np.sum(theta.reshape(1, n_components) * d_sq, axis=1, keepdims=True)
        )

        if grad_ind is not None:
            out = -d_sq[:, grad_ind : grad_ind + 1] * r
            if hess_ind is not None:
                out = -d_sq[:, hess_ind : hess_ind + 1] * out
            return out

        if derivative_params is not None:
            dx = np.atleast_2d(derivative_params["dx"])
            dr = -2.0 * theta.reshape(1, n_components) * dx * r
            return r, dr

        return r


class RatQuad(Kernel):
    """Product Rational Quadratic correlation kernel for multi-scale modeling.

    Computes:
        ``r(d) = prod_{p=1}^D (1 + d_p^2 / (2 * alpha_p * scale_p))^(-alpha_p)``
    with ``theta = [alpha_1, ..., alpha_D, scale_1, ..., scale_D]`` (length ``2 * D``).
    In 1D, this matches ``(1 + d^2 / (2 * alpha * scale))^(-alpha)``.
    """

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(d)
        theta = np.asarray(self.theta, dtype=float).ravel()
        n_components = d.shape[1]
        if theta.size != 2 * n_components:
            raise ValueError(
                f"RatQuad theta length ({theta.size}) must equal 2 * n_dim ({2 * n_components})."
            )

        alpha = np.maximum(theta[:n_components], 1e-12)
        scale = np.maximum(theta[n_components:], 1e-12)
        d_sq = d**2
        u = 1.0 + d_sq / (2.0 * alpha.reshape(1, -1) * scale.reshape(1, -1))
        r = np.prod(u ** (-alpha.reshape(1, -1)), axis=1, keepdims=True)

        if grad_ind is not None:
            # First-order log-derivatives A_p = d(ln f_p)/d(alpha_p), B_p = d(ln f_p)/d(scale_p)
            def _log_deriv(idx):
                if idx < n_components:
                    up = u[:, idx : idx + 1]
                    return 1.0 - 1.0 / up - np.log(up)
                p = idx - n_components
                return d_sq[:, p : p + 1] / (2.0 * (scale[p] ** 2) * u[:, p : p + 1])

            g_i = _log_deriv(grad_ind)
            if hess_ind is None:
                return g_i * r

            g_j = _log_deriv(hess_ind)
            p_i = grad_ind % n_components
            p_j = hess_ind % n_components
            if p_i != p_j:
                return g_i * g_j * r

            up = u[:, p_i : p_i + 1]
            if grad_ind < n_components and hess_ind < n_components:
                extra = ((up - 1.0) ** 2) / (alpha[p_i] * (up**2))
            elif grad_ind >= n_components and hess_ind >= n_components:
                extra = -g_i * (up + 1.0) / (scale[p_i] * up)
            else:
                extra = ((up - 1.0) ** 2) / (scale[p_i] * (up**2))
            return (g_i * g_j + extra) * r

        if derivative_params is not None:
            dx = np.atleast_2d(derivative_params["dx"])
            dr = -(dx / (scale.reshape(1, -1) * u)) * r
            return r, dr

        return r


class SpectralMixture(Kernel):
    """Normalized Spectral Mixture correlation kernel (Wilson & Adams, ICML 2013).

    For ``D``-dimensional lags ``d`` and ``Q`` spectral components:
        ``r(d) = (sum_{q=1}^Q w_q * prod_{p=1}^D exp(-2*pi^2 * d_p^2 * v_{q,p}) * cos(2*pi * d_p * mu_{q,p}))
                 / (sum_{q=1}^Q w_q)``,
    guaranteed positive semi-definite by Bochner's theorem with ``r(0) = 1`` and
    ``r(d) in [-1, 1]``.

    Parameter vector ``theta`` has length ``Q * (1 + 2 * D)`` laid out as:
        ``[w_1..w_Q, v_{1,1}..v_{Q,D}, mu_{1,1}..mu_{Q,D}]``.
    """

    def __init__(self, theta, n_components=None, n_dims=1):
        arr = np.asarray(theta, dtype=float).ravel()
        per_comp = 1 + 2 * int(n_dims)
        if arr.size % per_comp != 0 or arr.size == 0:
            raise ValueError(
                f"SpectralMixture theta length must be a positive multiple of (1 + 2*n_dims)={per_comp}, "
                f"got {arr.size}."
            )
        self.n_dims = int(n_dims)
        self.n_components = (
            int(n_components) if n_components is not None else (arr.size // per_comp)
        )
        if self.n_components * per_comp != arr.size:
            raise ValueError(
                f"SpectralMixture expected {self.n_components * per_comp} parameters, got {arr.size}."
            )
        super().__init__(arr)

    @classmethod
    def from_periodogram(cls, X, y, n_components=2):
        """Initialize a SpectralMixture kernel from the top-Q peaks of the detrended FFT periodogram.

        Frequencies are scaled to SMT's standardized input coordinates (``X / std(X)``).
        """
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        y_arr = np.asarray(y, dtype=float).ravel()
        n_samples, n_dims = X_arr.shape
        q = int(n_components)

        ws = [1.0 / q] * q
        vs = []
        mus = []
        per_dim_freqs = []
        for p in range(n_dims):
            u = X_arr[:, p]
            std_u = max(float(np.std(u)), 1e-6)
            dim_mus = []
            if n_samples >= 8 and float(u.max() - u.min()) > 1e-12:
                order = np.argsort(u)
                u_s, y_s = u[order], y_arr[order]
                poly = np.polyfit(u_s, y_s, 1)
                resid = y_s - np.polyval(poly, u_s)
                u_grid = np.linspace(u_s[0], u_s[-1], n_samples)
                r_grid = np.interp(u_grid, u_s, resid)
                dt = float(u_grid[1] - u_grid[0])
                if dt > 0:
                    freqs = np.fft.rfftfreq(n_samples, d=dt)
                    power = np.abs(np.fft.rfft(r_grid)) ** 2
                    power[0] = 0.0
                    span = float(u_s[-1] - u_s[0])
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
            while len(dim_mus) < q:
                dim_mus.append(0.05 * (len(dim_mus) + 1))
            per_dim_freqs.append(dim_mus[:q])

        for qi in range(q):
            for p in range(n_dims):
                vs.append(0.02)
                mus.append(per_dim_freqs[p][qi])

        return cls(theta=ws + vs + mus, n_components=q, n_dims=n_dims)

    def _unpack(self, d_dim):
        q = self.n_components
        th = np.asarray(self.theta, dtype=float).ravel()
        expected = q * (1 + 2 * d_dim)
        if th.size != expected:
            raise ValueError(
                f"SpectralMixture theta length ({th.size}) does not match Q*(1+2*D)={expected}."
            )
        w = np.maximum(th[:q], 1e-12)
        v = np.maximum(th[q : q + q * d_dim], 1e-12).reshape(q, d_dim)
        mu = th[q + q * d_dim : q + 2 * q * d_dim].reshape(q, d_dim)
        return w, v, mu

    @staticmethod
    def _prod_except(mat, skip_cols):
        """Product along axis=1 excluding column indices in skip_cols."""
        n_rows, n_cols = mat.shape
        out = np.ones((n_rows, 1), dtype=float)
        for col in range(n_cols):
            if col not in skip_cols:
                out *= mat[:, col : col + 1]
        return out

    def __call__(self, d, grad_ind=None, hess_ind=None, derivative_params=None):
        d = np.atleast_2d(np.asarray(d, dtype=float))
        n_rows, d_dim = d.shape
        q = self.n_components
        w, v, mu = self._unpack(d_dim)
        w_sum = float(np.sum(w))
        w_norm = w / w_sum

        # Per-component per-dimension factors: shape (N, Q, D)
        d3 = d[:, None, :]
        exp_f = np.exp(-2.0 * (np.pi**2) * (d3**2) * v[None, :, :])
        cos_f = np.cos(2.0 * np.pi * d3 * mu[None, :, :])
        sin_f = np.sin(2.0 * np.pi * d3 * mu[None, :, :])
        g_mat = exp_f * cos_f
        h_mat = exp_f * sin_f
        c_mat = np.prod(g_mat, axis=2)  # (N, Q)
        r = np.sum(w_norm[None, :] * c_mat, axis=1, keepdims=True)  # (N, 1)

        if grad_ind is not None:

            def _decode(idx):
                if idx < q:
                    return ("w", idx, -1)
                if idx < q + q * d_dim:
                    rem = idx - q
                    return ("v", rem // d_dim, rem % d_dim)
                rem = idx - q - q * d_dim
                return ("mu", rem // d_dim, rem % d_dim)

            def _dc_dphi(kind, qi, pi):
                if kind == "v":
                    return (
                        -2.0
                        * (np.pi**2)
                        * (d[:, pi : pi + 1] ** 2)
                        * c_mat[:, qi : qi + 1]
                    )
                # kind == "mu"
                p_excl = self._prod_except(g_mat[:, qi, :], {pi})
                return (
                    -2.0
                    * np.pi
                    * d[:, pi : pi + 1]
                    * h_mat[:, qi, pi : pi + 1]
                    * p_excl
                )

            k1, q1, p1 = _decode(grad_ind)
            if hess_ind is None:
                if k1 == "w":
                    return (c_mat[:, q1 : q1 + 1] - r) / w_sum
                return w_norm[q1] * _dc_dphi(k1, q1, p1)

            k2, q2, p2 = _decode(hess_ind)
            if k1 == "w" and k2 == "w":
                return (2.0 * r - c_mat[:, q1 : q1 + 1] - c_mat[:, q2 : q2 + 1]) / (
                    w_sum**2
                )
            if k1 == "w" and k2 != "w":
                delta = 1.0 if q1 == q2 else 0.0
                return ((delta - w_norm[q2]) / w_sum) * _dc_dphi(k2, q2, p2)
            if k1 != "w" and k2 == "w":
                delta = 1.0 if q1 == q2 else 0.0
                return ((delta - w_norm[q1]) / w_sum) * _dc_dphi(k1, q1, p1)

            # Both are inner parameters (v or mu)
            if q1 != q2:
                return np.zeros((n_rows, 1), dtype=float)
            if k1 == "v" and k2 == "v":
                d2c = (
                    4.0
                    * (np.pi**4)
                    * (d[:, p1 : p1 + 1] ** 2)
                    * (d[:, p2 : p2 + 1] ** 2)
                    * c_mat[:, q1 : q1 + 1]
                )
                return w_norm[q1] * d2c
            if k1 == "v" and k2 == "mu":
                p_excl = self._prod_except(g_mat[:, q1, :], {p2})
                d2c = (
                    4.0
                    * (np.pi**3)
                    * (d[:, p1 : p1 + 1] ** 2)
                    * d[:, p2 : p2 + 1]
                    * h_mat[:, q1, p2 : p2 + 1]
                    * p_excl
                )
                return w_norm[q1] * d2c
            if k1 == "mu" and k2 == "v":
                p_excl = self._prod_except(g_mat[:, q1, :], {p1})
                d2c = (
                    4.0
                    * (np.pi**3)
                    * (d[:, p2 : p2 + 1] ** 2)
                    * d[:, p1 : p1 + 1]
                    * h_mat[:, q1, p1 : p1 + 1]
                    * p_excl
                )
                return w_norm[q1] * d2c
            # Both are mu
            if p1 == p2:
                d2c = (
                    -4.0 * (np.pi**2) * (d[:, p1 : p1 + 1] ** 2) * c_mat[:, q1 : q1 + 1]
                )
            else:
                p_excl = self._prod_except(g_mat[:, q1, :], {p1, p2})
                d2c = (
                    4.0
                    * (np.pi**2)
                    * d[:, p1 : p1 + 1]
                    * d[:, p2 : p2 + 1]
                    * h_mat[:, q1, p1 : p1 + 1]
                    * h_mat[:, q1, p2 : p2 + 1]
                    * p_excl
                )
            return w_norm[q1] * d2c

        if derivative_params is not None:
            dx = np.atleast_2d(np.asarray(derivative_params["dx"], dtype=float))
            dx3 = dx[:, None, :]
            exp_x = np.exp(-2.0 * (np.pi**2) * (dx3**2) * v[None, :, :])
            cos_x = np.cos(2.0 * np.pi * dx3 * mu[None, :, :])
            sin_x = np.sin(2.0 * np.pi * dx3 * mu[None, :, :])
            g_x = exp_x * cos_x
            dg_x = (
                -4.0 * (np.pi**2) * dx3 * v[None, :, :] * cos_x
                - 2.0 * np.pi * mu[None, :, :] * sin_x
            ) * exp_x

            dr = np.zeros((n_rows, d_dim), dtype=float)
            for qi in range(q):
                for p in range(d_dim):
                    p_excl = self._prod_except(g_x[:, qi, :], {p})
                    dr[:, p : p + 1] += w_norm[qi] * dg_x[:, qi, p : p + 1] * p_excl
            return r, dr

        return r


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
