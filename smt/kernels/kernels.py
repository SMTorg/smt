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
