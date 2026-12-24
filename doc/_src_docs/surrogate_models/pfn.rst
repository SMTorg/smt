Prior-Data Fitted Networks (PFN)
================================

``PFN`` wraps pretrained **Prior-Data Fitted Network** (PFN) / **Tabular Foundation Model** regressors as a native SMT ``SurrogateModel`` [1]_ [2]_. Instead of fitting kernel hyperparameters per dataset like Gaussian Processes, a frozen PFN approximates the Bayesian posterior predictive distribution :math:`p(y_* \mid \mathbf{x}_*, \mathcal{D})` in a single in-context forward pass.

Recent mixed-variable engineering benchmarks [6]_ show that pretrained tabular foundation surrogates are particularly effective on **ordinal + continuous** engineering design problems (e.g., gear tooth counts, plate gauges, catalog levels) and heavily penalized objectives, while Gaussian Processes (``KRG``, ``GPX``, ``GEKPLS``, ``MFCK``) remain preferable for high-precision smooth physics interpolation, analytical MDO derivatives, gradient-enhanced modeling, and multi-fidelity surrogates.

Supported Open-Source / Open-Weights Backends
---------------------------------------------

``PFN`` is vendor-neutral and keeps SMT's core installation lightweight (all PFN backends are optional extras). Under ``backend="auto"``, SMT prefers permissive OSI open-source / open-weights backends first:

.. list-table:: Supported PFN backends and licenses
   :header-rows: 1
   :widths: 15 20 25 20 20

   * - Backend
     - Optional install
     - Code & weights license
     - Native UQ output
     - Notes
   * - ``"tabicl"`` (default)
     - ``pip install smt["pfn"]`` (``tabicl>=2.0``)
     - **BSD-3-Clause** (code, training & weights)
     - Mean, variance, arbitrary quantiles
     - TabICLv2 (Inria SODA) [3]_; exact BSD match with SMT.
   * - ``"tabdpt"``
     - ``pip install smt["pfn-tabdpt"]`` (``tabdpt>=1.3``)
     - **Apache-2.0** (inference code & weights)
     - ``BarDistribution`` (``logits`` + ``borders``)
     - TabDPT 1.3 (Layer 6 AI) [4]_; exact non-Gaussian histogram EI.
   * - ``"mitra"``
     - ``pip install smt["pfn-mitra"]`` (``mitra-finetune>=0.3``)
     - **Apache-2.0** (code & weights)
     - 1,000-bin distributional checkpoint
     - Mitra-v2 (Amazon / AutoGluon) [5]_; pass local ``checkpoint_path``.
   * - ``"tabpfn"``
     - ``pip install smt["pfn-tabpfn"]`` (``tabpfn>=2.0``)
     - Apache-2.0 code; **v2 weights** Prior Labs modified Apache-2.0; **v2.5/v3+ weights non-commercial**
     - ``FullSupportBarDistribution`` & quantiles
     - TabPFN (Prior Labs) [2]_; verify checkpoint license before commercial use.
   * - ``"custom"``
     - Pass ``estimator=...``
     - User-controlled
     - ``output_type``, ``predict_quantiles``, or ``return_std=True``
     - Accepts any fitted/unfitted estimator instance or zero-arg factory.

Key Capabilities
----------------

- **Native mixed-variable DesignSpace routing**:

  - ``CategoricalVariable`` columns are automatically converted to unordered ``pandas.Categorical`` columns (when ``pandas`` is installed and ``categorical_encoding != "numeric"``) and their indices are forwarded via ``categorical_features_indices`` where supported, preventing artificial numerical ordering across nominal choices (e.g., material or cross-section types).
  - ``OrdinalVariable`` columns with numeric levels (e.g., standard gauges ``[0.0625, 0.125, 0.25, 0.5]``) are projected to their nearest valid physical numeric level rather than raw integer indices, preserving order and physical spacing [6]_.
  - ``FloatVariable`` and ``IntegerVariable`` remain numeric.

- **Full non-Gaussian UQ & Bayesian Optimization**:

  - ``predict_values(x)`` and ``predict_variances(x)`` plug directly into SMT workflows and ``EGO``.
  - ``predict_quantiles(x, alphas=(0.1, 0.5, 0.9))`` exposes asymmetric / skewed prediction intervals.
  - ``predict_ei(x, f_min=None)`` computes exact minimization Expected Improvement :math:`\mathbb{E}[\max(f_{\min} - Y(\mathbf{x}), 0)]` directly over histogram bars (``tabdpt``, ``tabpfn``) or piecewise-linear quantile curves (``tabicl``), and is automatically used by ``EGO(surrogate=PFN(...), criterion="EI")``.

- **Multi-output & offline HPC support**:

  - Automatically fits one estimator per output column for ``ny > 1``.
  - Supports local checkpoints via ``checkpoint_path`` (avoiding Hugging Face downloads on air-gapped clusters) and ``save()`` / ``PFN.load()`` persistence.

References
----------

.. [1] S. Müller, N. Hollmann, S. P. Arango, J. Grabocka, and F. Hutter, Transformers Can Do Bayesian Inference, ICLR 2022; see also S. Müller et al., PFNs4BO: In-Context Learning for Bayesian Optimization, ICML 2023.
.. [2] N. Hollmann, S. Müller, L. Purucker, et al., Accurate predictions on small data with a tabular foundation model (TabPFN), Nature 637 (2025) 319--326.
.. [3] J. Qu, D. Holzmüller, G. Varoquaux, and M. Le Morvan, TabICL / TabICLv2: A Tabular Foundation Model for In-Context Learning on Large Data, Inria SODA (2025--2026), https://github.com/soda-inria/tabicl.
.. [4] J. Ma et al., TabDPT: Scaling Tabular Foundation Models on Real Data, Layer 6 AI (2025), https://github.com/layer6ai-labs/TabDPT-inference.
.. [5] X. Zhang et al., Mitra-v2: Mixed Synthetic Priors for Tabular Foundation Models, Amazon / AutoGluon (2026), arXiv:2609.04540.
.. [6] C. Hatterer, R. T.-Y. Yu, and F. Ahmed, Order or Not: TabPFN in Mixed-Variable Bayesian Optimization for Engineering Design, arXiv:2612.37870 (2026).

Usage
-----

Mixed-variable surrogate modeling and non-Gaussian Expected Improvement
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

  import numpy as np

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
  xt, _ = ds.sample_valid_x(25)
  yt = (np.sin(xt[:, 0]) + 0.5 * xt[:, 1] - 0.8 * (xt[:, 2] == 1)).reshape(-1, 1)

  # Default backend='auto' uses BSD-3-Clause TabICLv2 when installed (pip install smt["pfn"])
  sm = PFN(backend="auto", design_space=ds, seed=42, print_global=False)
  sm.set_training_values(xt, yt)
  sm.train()

  xq, _ = ds.sample_valid_x(10)
  mean = sm.predict_values(xq)
  var = sm.predict_variances(xq)
  quantiles = sm.predict_quantiles(xq, alphas=[0.1, 0.5, 0.9])
  ei = sm.predict_ei(xq)  # non-Gaussian EI relative to min(yt)

Using ``PFN`` inside ``EGO``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

  from smt.applications import EGO
  from smt.surrogate_models import PFN

  def obj(x):
      x = np.atleast_2d(x)
      return ((x[:, 0] - 2.0) ** 2 + 0.3 * x[:, 1] - (x[:, 2] == 1)).reshape(-1, 1)

  ego = EGO(
      n_iter=15,
      n_doe=12,
      criterion="EI",
      surrogate=PFN(backend="tabicl", design_space=ds, print_global=False),
      seed=42,
  )
  x_opt, y_opt, _, x_data, y_data = ego.optimize(fun=obj)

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
  *  -  backend
     -  auto
     -  ['auto', 'tabicl', 'tabdpt', 'mitra', 'tabpfn', 'custom']
     -  ['str']
     -  PFN backend to instantiate ('auto' prefers BSD-3-Clause 'tabicl', then 'tabdpt', 'mitra', 'tabpfn')
  *  -  estimator
     -  None
     -  None
     -  ['object']
     -  Optional user-provided PFN / probabilistic regressor instance or zero-argument factory callable
  *  -  estimator_kwargs
     -  None
     -  None
     -  ['NoneType', 'dict']
     -  Optional keyword arguments forwarded to the backend estimator constructor
  *  -  device
     -  auto
     -  None
     -  ['str']
     -  Compute device ('auto', 'cpu', 'cuda', 'mps')
  *  -  checkpoint_path
     -  None
     -  None
     -  ['NoneType', 'str']
     -  Optional local path/directory for pretrained weights (enables offline HPC runs)
  *  -  seed
     -  42
     -  None
     -  ['NoneType', 'Integral']
     -  Random seed forwarded to the underlying PFN estimator
  *  -  n_quantiles
     -  99
     -  None
     -  ['Integral']
     -  Number of quantile levels in (0, 1) used for quantile-based EI and fallback variance
  *  -  categorical_encoding
     -  auto
     -  ['auto', 'dataframe', 'numeric']
     -  ['str']
     -  How CategoricalVariable columns are passed ('auto' uses unordered pandas.Categorical DataFrames when available)
  *  -  categorical_features
     -  None
     -  None
     -  ['NoneType', 'list', 'tuple', 'ndarray']
     -  Optional 0-based categorical column indices when design_space is not set
  *  -  xlimits
     -  None
     -  None
     -  ['NoneType', 'list', 'ndarray']
     -  Continuous variable bounds [nx, 2]
  *  -  design_space
     -  None
     -  None
     -  ['NoneType', 'BaseDesignSpace', 'list', 'ndarray']
     -  SMT DesignSpace defining continuous, integer, ordinal, and categorical variables
