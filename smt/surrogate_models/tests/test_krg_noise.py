"""
Author: Andres Lopez-Lopera <<andres.lopez_lopera@onera.fr>>

This package is distributed under New BSD license.
"""

import unittest

import numpy as np

from smt.surrogate_models import KRG
from smt.utils.sm_test_case import SMTestCase


class Test(SMTestCase):
    def test_predict_output(self):
        xt = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        yt = np.array([0.0, 1.0, 1.5, 1.1, 1.0])

        # Adding noisy repetitions
        yt_std_rand = np.std(yt) * np.random.uniform(size=yt.shape)
        xt_full = np.array(3 * xt.tolist())
        yt_full = np.concatenate((yt, yt + 0.2 * yt_std_rand, yt - 0.2 * yt_std_rand))

        sm = KRG(
            theta0=[1.0],
            eval_noise=True,
            use_het_noise=True,
            n_start=1,
            hyper_opt="Cobyla",
        )
        sm.set_training_values(xt_full, yt_full)
        sm.train()

        yt = yt.reshape(-1, 1)
        y = sm.predict_values(xt)
        t_error = np.linalg.norm(y - yt) / np.linalg.norm(yt)
        self.assert_error(t_error, 0.0, 1e-2)

    def test_het_noise_output_shapes(self):
        xt = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        y1 = np.tile([0.0, 1.0, 1.5, 1.1, 1.0], 2)
        y2 = np.tile([2.0, -1.0, 0.5, 3.0, 1.0], 2)
        x = np.array([[0.5], [2.5]])

        def train(yt):
            sm = KRG(
                theta0=[1.0],
                hyper_opt="NoOp",
                eval_noise=True,
                use_het_noise=True,
                print_global=False,
            )
            sm.set_training_values(xt, yt)
            sm.train()
            return sm

        sm1 = train(y1)
        self.assertEqual(sm1.predict_values(x).shape, (2, 1))
        self.assertEqual(sm1.predict_derivatives(x, 0).shape, (2, 1))
        self.assertEqual(sm1.predict_variances(x).shape, (2, 1))

        sm2 = train(y2)
        sm12 = train(np.column_stack((y1, y2)))
        np.testing.assert_allclose(
            sm12.predict_values(x),
            np.hstack((sm1.predict_values(x), sm2.predict_values(x))),
        )
        np.testing.assert_allclose(
            sm12.predict_derivatives(x, 0),
            np.hstack((sm1.predict_derivatives(x, 0), sm2.predict_derivatives(x, 0))),
        )

    def test_predict_variance(self):
        # defining the training data
        xt = np.array([0.0, 1.0, 2.0, 2.5, 4.0])
        yt = np.array([0.0, 1.0, 1.5, 1.1, 1.0])

        # defining the models
        sm_noise_free = KRG()  # noise-free Kriging model
        sm_noise_fixed = KRG(
            noise0=[1e-1], print_global=False
        )  # noisy Kriging model with fixed variance
        sm_noise_estim = KRG(
            noise0=[1e-1],
            eval_noise=True,
            noise_bounds=[1e-2, 1000.0],
            print_global=False,
        )  # noisy Kriging model with estimated variance
        sm_het_noise_estim = KRG(
            noise0=np.array([1e-2, 2e-2, 3e-2, 4e-2, 5e-2]),  # test with numpy array
            use_het_noise=True,
            print_global=False,
        )  # heteroscedastic noisy Kriging model

        # training the models
        sm_noise_free.set_training_values(xt, yt)
        sm_noise_free.train()

        sm_noise_fixed.set_training_values(xt, yt)
        sm_noise_fixed.train()

        sm_noise_estim.set_training_values(xt, yt)
        sm_noise_estim.train()

        sm_het_noise_estim.set_training_values(xt, yt)
        sm_het_noise_estim.train()

        # predictions at training points
        x = xt

        # error message in case if test case got failed

        # the Variance (interpolation case without noise) must be =/ 0
        var_noise_free = sm_noise_free.predict_variances(x)  # predictive variance
        self.assert_error(np.linalg.norm(var_noise_free), 0.0, 1e-5)

        # the Variance (regression case with noise) must be =/ 0
        var_noise_fixed = sm_noise_fixed.predict_variances(x)  # predictive variance
        self.assert_error(np.linalg.norm(var_noise_fixed), 0.04768, 1e-5)
        var_noise_estim = sm_noise_estim.predict_variances(x)  # predictive variance
        self.assert_error(np.linalg.norm(var_noise_estim), 0.0064, 5e-3)
        var_het_noise_estim = sm_het_noise_estim.predict_variances(
            x
        )  # predictive variance
        self.assert_error(np.linalg.norm(var_het_noise_estim), 0.02, 1e-3)

    def test_null_predict_variance_ri_at_data_points(self):
        # defining the training data
        xt = np.array([0.0, 1.0, 2.0, 2.5, 4.0])
        yt = np.array([0.0, 1.0, 1.5, 1.1, 1.0])

        # defining the models
        sm_noisy = KRG(noise0=[1e-1], print_global=False, is_ri=True)
        # training the models
        sm_noisy.set_training_values(xt, yt)
        sm_noisy.train()

        var_estim_free = sm_noisy.predict_variances(xt, is_ri=False)
        var_estim_noisy = sm_noisy.predict_variances(xt, is_ri=True)

        # the variances with re-interpolation should be lower than without
        for var_free, var_noisy in zip(var_estim_free, var_estim_noisy):
            self.assertTrue(
                var_noisy < var_free,
                f"Expected var_noisy < var_free but got {var_noisy} >= {var_free}",
            )

        # the variances with re-interpolation should be close to zero
        for var_noisy in var_estim_noisy:
            self.assertTrue(
                var_noisy < 1e-2,
                f"Expected var_noisy = var_free but got {var_noisy} >= 0",
            )


if __name__ == "__main__":
    unittest.main()
