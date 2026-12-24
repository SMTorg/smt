Prior-Data Fitted Networks (PFN)
================================

``PFN`` is a thin wrapper that adapts pretrained tabular foundation models to the surrogate models API of SMT.
A Prior-Data Fitted Network [1]_ is a transformer trained beforehand on many regression datasets. It receives the training points as context and returns
an approximate posterior predictive distribution, without fitting any hyperparameter to the data.

``PFN`` handles continuous, integer, ordinal and categorical variables, and provides predictive variances, quantiles and an Expected Improvement usable by ``EGO``.

You will need to install the extra dependency with the command: ``pip install "smt[pfn]"``

The built-in model is TabICLv2 [2]_, from the ``tabicl`` package. Its code and its weights are both released under the BSD-3-Clause license.

Another regressor can be passed with the ``estimator`` option, subject to its own license. It must provide ``fit(X, y)`` and ``predict(X)`` and, for variances, quantiles
and Expected Improvement, either ``predict(X, output_type="quantiles", alphas=[...])`` like TabICL or ``predict(X, return_std=True)`` like scikit-learn.

Variables and predictions
-------------------------

* Ordinal variables with numeric levels are passed as their physical values, other ordinal variables as level indices.

* Categorical variables are passed as integer codes, in ``pandas`` categorical columns when ``pandas`` is installed.

* Inactive variables of hierarchical design spaces are imputed, but the model is not told which variables are inactive.

* ``predict_quantiles(x, alphas)`` returns quantiles of the predictive distribution, which is not assumed to be Gaussian.

* ``predict_ei(x, f_min)`` integrates the improvement over the predicted quantiles. ``EGO`` uses it when ``criterion="EI"``.

* With several outputs, one independent model is used per output.

Limitations
-----------

* ``PFN`` does not implement derivatives. ``EGO`` therefore evaluates its criterion on a few batches of candidate points instead of using a gradient-based optimizer.

* Each prediction call runs the whole network, so predict many points at once. On CPU, expect a slower optimization than with ``KRG``.
  Passing ``estimator_kwargs={"kv_cache": True}`` speeds up repeated predictions of a few points, but uses more memory and makes saved files much larger.

* On smooth and noise-free functions, Gaussian processes such as ``KRG`` can be much more accurate. Compare both on your problem.

* Variances and Expected Improvement are computed from ``n_quantiles`` predicted quantiles, and are therefore approximate.

* TabICLv2 encodes categorical columns as integers internally, and a level missing from the training data is encoded as unknown.

* The weights are downloaded from Hugging Face on first use. For offline use, give an existing local file with ``checkpoint_path``.
  A model written by ``save`` does not contain the weights: they must also be available when it is loaded.

* Published evidence for engineering design is limited. A benchmark of TabPFN-v3 against Gaussian processes [3]_ reports an advantage of TabPFN-v3 on ordinal
  engineering problems, while the comparison on categorical engineering problems is unresolved. TabICLv2 is not evaluated there, so these results do not apply to it.

References
----------

.. [1] Müller, S., Hollmann, N., Pineda Arango, S., Grabocka, J., and Hutter, F. (2022). Transformers Can Do Bayesian Inference. ICLR 2022. `arXiv:2112.10510 <https://arxiv.org/abs/2112.10510>`_

.. [2] Qu, J., Holzmüller, D., Varoquaux, G., and Le Morvan, M. (2026). TabICLv2: A better, faster, scalable, and open tabular foundation model. `ICML 2026 <https://proceedings.mlr.press/v306/qu26a.html>`_, `arXiv:2602.11139 <https://arxiv.org/abs/2602.11139>`_

.. [3] Hatterer, C., Yu, R. T.-Y., and Ahmed, F. (2026). Order or Not: TabPFN in Mixed-Variable Bayesian Optimization for Engineering Design. `arXiv:2612.37870 <https://arxiv.org/abs/2612.37870>`_

Usage
-----

.. code-block:: python

  import numpy as np

  from smt.applications import EGO
  from smt.design_space import (
      CategoricalVariable,
      DesignSpace,
      FloatVariable,
      OrdinalVariable,
  )
  from smt.surrogate_models import PFN

  ds = DesignSpace(
      [
          FloatVariable(0.0, 5.0),
          OrdinalVariable([0.0625, 0.125, 0.25, 0.5]),
          CategoricalVariable(["steel", "aluminum", "titanium"]),
      ]
  )


  def fun(x):
      # ordinal and categorical variables are given as level indices
      return ((x[:, 0] - 2.0) ** 2 + 0.3 * x[:, 1] - (x[:, 2] == 1)).reshape(-1, 1)


  xt, _ = ds.sample_valid_x(25)
  yt = fun(xt)

  sm = PFN(design_space=ds, print_global=False)
  sm.set_training_values(xt, yt)
  sm.train()

  x, _ = ds.sample_valid_x(10)
  y = sm.predict_values(x)
  s2 = sm.predict_variances(x)
  q = sm.predict_quantiles(x, alphas=[0.1, 0.5, 0.9])
  ei = sm.predict_ei(x)

  # Bayesian optimization
  ego = EGO(
      n_iter=5,
      criterion="EI",
      xdoe=xt,
      ydoe=yt,
      surrogate=PFN(design_space=ds, print_global=False),
      n_start=5,
      seed=42,
  )
  x_opt, y_opt, _, _, _ = ego.optimize(fun=fun)

Options
-------

.. list-table:: List of options
  :header-rows: 1
  :widths: 15, 10, 20, 20, 30
  :stub-columns: 0

  *  -  Option
     -  Default
     -  Acceptable values
     -  Acceptable types
     -  Description
  *  -  print_global
     -  True
     -  None
     -  ['bool']
     -  Global print toggle. If False, all printing is suppressed
  *  -  print_training
     -  True
     -  None
     -  ['bool']
     -  Whether to print training information
  *  -  print_prediction
     -  True
     -  None
     -  ['bool']
     -  Whether to print prediction information
  *  -  print_problem
     -  True
     -  None
     -  ['bool']
     -  Whether to print problem information
  *  -  print_solver
     -  True
     -  None
     -  ['bool']
     -  Whether to print solver information
  *  -  estimator
     -  None
     -  None
     -  None
     -  Regressor, or function without argument returning one, used instead of the built-in model
  *  -  estimator_kwargs
     -  None
     -  None
     -  ['NoneType', 'dict']
     -  Extra arguments of TabICLRegressor. {'kv_cache': True} speeds up repeated predictions of a few points, but uses more memory and makes saved files much larger
  *  -  device
     -  auto
     -  None
     -  ['str']
     -  Compute device of the built-in model ('auto', 'cpu', 'cuda', 'mps')
  *  -  checkpoint_path
     -  None
     -  None
     -  ['NoneType', 'str']
     -  Local path of the built-in model weights, for offline use
  *  -  seed
     -  42
     -  None
     -  ['NoneType', 'Integral']
     -  Random seed of the built-in model
  *  -  n_quantiles
     -  99
     -  None
     -  ['Integral']
     -  Number of quantiles used to compute variances and expected improvement
  *  -  categorical_features
     -  None
     -  None
     -  ['NoneType', 'list', 'tuple', 'ndarray']
     -  Indices of integer-coded categorical inputs when no design_space is given
  *  -  xlimits
     -  None
     -  None
     -  ['NoneType', 'list', 'ndarray']
     -  definition of a design space of float (continuous) variables: array-like of size nx x 2 (lower, upper bounds)
  *  -  design_space
     -  None
     -  None
     -  ['NoneType', 'BaseDesignSpace', 'list', 'ndarray']
     -  definition of the (hierarchical) design space: use `smt.design_space.DesignSpace` as the main API. Also accepts list of float variable bounds
