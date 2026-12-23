Kriging (KRG)
=============

Kriging is an interpolating model that is a linear combination of a known function :math:`f_i({\bf x})` which is added to a realization of a stochastic process :math:`Z({\bf x})`

.. math ::
  \hat{y} = \sum\limits_{i=1}^k\beta_if_i({\bf x})+Z({\bf x}).

:math:`Z({\bf x})` is a realization of a stochastic process with mean zero and spatial covariance function given by

.. math ::
  cov\left[Z\left({\bf x}^{(i)}\right),Z\left({\bf x}^{(j)}\right)\right] =\sigma^2R\left({\bf x}^{(i)},{\bf x}^{(j)}\right)
	
where :math:`\sigma^2` is the process variance, and :math:`R` is the correlation.
Four types of correlation functions are available in SMT.

Exponential correlation function (Ornstein-Uhlenbeck process):

.. math ::
  \prod\limits_{l=1}^{nx}\exp\left(-\theta_l\left|x_l^{(i)}-x_l^{(j)}\right|\right),  \quad \forall\ \theta_l\in\mathbb{R}^+
  
Squared Exponential (Gaussian) correlation function:

.. math ::
  \prod\limits_{l=1}^{nx}\exp\left(-\theta_l\left(x_l^{(i)}-x_l^{(j)}\right)^{2}\right),  \quad \forall\ \theta_l\in\mathbb{R}^+

Exponential correlation function with a variable power:

.. math ::
  \prod\limits_{l=1}^{nx}\exp\left(-\theta_l\left|x_l^{(i)}-x_l^{(j)}\right|^{p}\right),  \quad \forall\ \theta_l\in\mathbb{R}^+
  
In order to have a better condition number for the Gaussian correlation  matrices, the power exponential kernel is considered with power = 1.9 by default (see Zimmermann, R. (2015). 'On the condition number anomaly of Gaussian correlation matrices'. Linear Algebra and its Applications, 466, 512-526 and Schoenberg, I. J. [1938], 'Metric spaces and positive definite functions', Transactions  of the American Mathematical Society 44, 522–536)

Matérn 5/2 correlation function:

.. math ::
  \prod\limits_{l=1}^{nx} \left(1 + \sqrt{5}\theta_{l}\left|x_l^{(i)}-x_l^{(j)}\right| + \frac{5}{3}\theta_{l}^{2}\left(x_l^{(i)}-x_l^{(j)}\right)^{2}\right) \exp\left(-\sqrt{5}\theta_{l}\left|x_l^{(i)}-x_l^{(j)}\right|\right),  \quad \forall\ \theta_l\in\mathbb{R}^+

Matérn 3/2 correlation function:

.. math ::
  \prod\limits_{l=1}^{nx} \left(1 + \sqrt{3}\theta_{l}\left|x_l^{(i)}-x_l^{(j)}\right|\right) \exp\left(-\sqrt{3}\theta_{l}\left|x_l^{(i)}-x_l^{(j)}\right|\right),  \quad \forall\ \theta_l\in\mathbb{R}^+
  
Exponential Squared Sine correlation function:

.. math ::
  \prod\limits_{l=1}^{nx}\exp\left(-\theta_{l_1} \left( \sin \left( \theta_{l_2} \left( x_l^{(i)}-x_l^{(j)} \right)\right)^{2} \right)  \right),  \quad \forall\ \theta_l\in\mathbb{R}^+


These correlation functions are called by 'abs_exp' (exponential), 'squar_exp' (Gaussian), 'matern52','matern32' and 'squar_sin_exp' in SMT.

The deterministic term :math:`\sum\limits_{i=1}^k\beta_i f_i({\bf x})` can be replaced by a constant, a linear model, or a quadratic model.
These three types are available in SMT.

In the implementations, data are normalized by substracting the mean from each variable (indexed by columns in X), and then dividing the values of each variable by its standard deviation:

.. math ::
  X_{\text{norm}} = \frac{X - X_{\text{mean}}}{X_{\text{std}}}

All SMT kriging implementations work with only one-dimensional output (ie output training data must be vector-like).

More details about the Kriging approach could be found in [1]_.

Stationary and spectral kernel objects (``smt.kernels``)
--------------------------------------------------------

In addition to string identifiers, ``KRG(corr=...)`` accepts composable ``Kernel`` objects from ``smt.kernels`` [4]_. ``smt.kernels`` covers stationary positive-definite correlation functions :math:`R(d)` on componentwise absolute lags :math:`d = |{\bf x} - {\bf x}'|` with :math:`R(0) = 1` (Bochner class). Non-stationary linear/quadratic trends are handled via ``KRG(poly="linear" | "quadratic")`` and white observation noise via ``KRG(eval_noise=True)``.

.. list-table:: Overview of stationary kernels and combinators in ``smt.kernels``
   :header-rows: 1
   :widths: 26 24 50

   * - Kernel / Combinator
     - Built-in string / alias
     - Description & special cases
   * - ``SquarExp(theta)``
     - ``"squar_exp"``
     - Squared-exponential (RBF / Gaussian, :math:`C^\infty`) directly on componentwise lags :math:`d = |{\bf x} - {\bf x}'|`.
   * - ``PowExp(theta)``
     - ``"abs_exp"``, ``"pow_exp"``
     - Exponential (:math:`p = 1`) and powered-exponential (:math:`0 < p \le 2`).
   * - ``Matern32`` / ``Matern52``
     - ``"matern32"``, ``"matern52"``
     - Tensor-product Matérn correlation kernels (:math:`\nu = 3/2, 5/2`).
   * - ``SquarSinExp(theta)``
     - ``"squar_sin_exp"``
     - Periodic squared-sine exponential kernel; combine with ``SquarExp`` via ``*`` for locally periodic behavior.
   * - ``RatQuad(theta)``
     - —
     - Product Rational Quadratic :math:`\prod_{p=1}^{D} (1 + d_p^2 / (2 \alpha_p s_p))^{-\alpha_p}` [4]_, with ``theta = [alpha_1..alpha_D, s_1..s_D]``. Reduces to Cauchy at :math:`\alpha_p = 1` and normalized Inverse Multiquadric at :math:`\alpha_p = 1/2`.
   * - ``Wendland(theta, smoothness=2)``
     - —
     - Compactly supported radial Wendland kernel (:math:`C^2` or :math:`C^4`) [7]_ on :math:`u = \sqrt{\sum_p \theta_p d_p^2}` with automatic dimension-safe exponent (:math:`r(d) = 0` for :math:`u \ge 1`).
   * - ``Cosine(theta)``
     - —
     - Single-frequency Bochner cosine kernel :math:`\prod_p \cos(2\pi \theta_p d_p)`; composes cleanly with decay kernels via ``*``.
   * - ``Sinc(theta)``
     - —
     - Band-limited Bochner boxcar spectral kernel :math:`\prod_p \sin(\pi \theta_p d_p) / (\pi \theta_p d_p)`.
   * - ``SpectralMixture(...)``
     - —
     - Normalized Bochner tensor-product spectral mixture [5]_ with ``w_1 = 1`` fixed (``(Q - 1) + 2 Q D`` parameters) and ``SpectralMixture.from_periodogram(X, y, n_components)`` for FFT initialization.
   * - ``BochnerKernel(...)``
     - —
     - General stationary Bochner spectral-integral kernel :math:`\sum_m \tilde{w}_m \prod_p \cos(2\pi \theta_p \omega_{m,p} d_p)` from arbitrary discrete frequencies/weights or ``BochnerKernel.from_spectral_density(S, omega_max, n_quad)``.
   * - ``+``, ``*``, ``NormalizedKernel``, ``WeightedSum``, ``DimKernel``, ``ANOVAKernel``
     - —
     - Algebraic kernel composition, convex combinations, coordinate slicing, and additive/interaction decompositions [3]_ [6]_.

When using ``SpectralMixture(theta, n_components, n_dims)``, because ``theta_bounds`` is shared across weights, spectral variances, and standardized frequencies, adjust ``theta_bounds``, use multi-start optimization (e.g., ``n_start >= 5``), and add a small ``nugget`` (e.g., ``1e-6``) for nearly pure periodic or multimodal series.

.. code-block:: python

   import numpy as np
   from smt.kernels import (
       BochnerKernel,
       Cosine,
       RatQuad,
       Sinc,
       SpectralMixture,
       SquarExp,
       SquarSinExp,
       WeightedSum,
       Wendland,
   )
   from smt.surrogate_models import KRG

   xt = np.linspace(0.0, 4.0, 60).reshape(-1, 1)
   yt = np.sin(2.0 * np.pi * 0.9 * xt).ravel() + 0.5 * np.sin(2.0 * np.pi * 2.1 * xt).ravel()
   xe = np.linspace(4.0, 5.5, 40).reshape(-1, 1)
   ye = np.sin(2.0 * np.pi * 0.9 * xe).ravel() + 0.5 * np.sin(2.0 * np.pi * 2.1 * xe).ravel()

   # Spectral Mixture initialized from the FFT periodogram (extrapolation RMSE ~0.001 vs ~0.77 for squar_exp)
   k_sm = SpectralMixture.from_periodogram(xt, yt, n_components=2)
   sm = KRG(corr=k_sm, poly="constant", n_start=5, nugget=1e-6, seed=42, print_global=False)
   sm.set_training_values(xt, yt)
   sm.train()
   rmse_sm = np.sqrt(np.mean((sm.predict_values(xe).ravel() - ye) ** 2))

   sm_se = KRG(corr="squar_exp", poly="constant", n_start=5, nugget=1e-6, seed=42, print_global=False)
   sm_se.set_training_values(xt, yt)
   sm_se.train()
   rmse_se = np.sqrt(np.mean((sm_se.predict_values(xe).ravel() - ye) ** 2))

   # Cookbook-style composite kernel (smooth trend + locally periodic + multi-scale rational quadratic)
   k_comp = WeightedSum(
       [SquarExp([0.5]), SquarExp([0.5]) * SquarSinExp([0.5, 1.0]), RatQuad([1.0, 1.0])]
   )
   sm_comp = KRG(corr=k_comp, poly="linear", n_start=5, nugget=1e-6, seed=42, print_global=False)
   sm_comp.set_training_values(xt, yt)
   sm_comp.train()

   # Compact-support C^4 Wendland and general Bochner spectral-integral kernel (Student-t spectrum -> Matern-nu)
   k_wendland = Wendland([0.5], smoothness=4)
   k_bochner = BochnerKernel.from_spectral_density(
       lambda w: (1.0 + (2.0 * np.pi * w) ** 2 / 3.0) ** (-2.0), omega_max=10.0, n_quad=48
   )
   k_osc = Sinc([0.5]) + Wendland([0.5], smoothness=2) * Cosine([0.9])

``BochnerKernel.from_spectral_density`` reuses SMT's Gauss-Legendre quadrature utility (``smt.utils.quadrature.gauss_legendre_grid``) for uniform quadrature orders. Complementary Mercer / Karhunen-Loève Nyström eigen-decomposition and trajectory sampling for any trained ``KRG`` kernel are available in ``smt.surrogate_models.krg_based.krg_sampling`` (``eig_grid``, ``evaluate_eigen_function``, ``sample_eigen``); see the `Kernel Tutorial <https://github.com/SMTorg/smt/blob/master/tutorial/Kernels/SMT_Kernel_tutorial.ipynb>`_ and `GP Sampling Tutorial <https://github.com/SMTorg/smt/blob/master/tutorial/Misc/SMT_GP_Sampling.ipynb>`_.

Kernel composition and additive/interaction kernels (``smt.kernels``)
---------------------------------------------------------------------

``KRG(corr=...)`` supports arbitrary additive and multiplicative ``Operator`` expressions built from ``smt.kernels`` objects (using ``+`` and ``*``). ``Operator`` expressions passed to ``KRG(corr=...)`` are automatically wrapped in ``NormalizedKernel`` so that the correlation function satisfies :math:`R(0) = 1` and :math:`R(d) \in [-1, 1]` with exact quotient-rule gradients, Hessians, and spatial derivatives:

* ``NormalizedKernel(corr)`` rescales any positive-at-zero composite kernel via :math:`R(d) = \mathrm{corr}(d) / \mathrm{corr}(0)`, caching :math:`\mathrm{corr}(0)` while :math:`\theta` is unchanged.
* ``WeightedSum(branches, weights=None)`` forms an identifiable convex combination :math:`R(d) = (B_1(d) + \sum_{j=2}^{M} w_j B_j(d)) / (1 + \sum_{j=2}^{M} w_j)` with ``w_1 = 1`` fixed (``M - 1`` free weight ratios jointly optimized with branch hyperparameters). Additive or constant-scaled operator branches are automatically wrapped in ``NormalizedKernel`` so that :math:`B_j(0) = 1`; custom leaf ``Kernel`` subclasses must satisfy :math:`B_j(0) = 1`.
* ``DimKernel(base_kernel, dims)`` restricts a kernel to selected input coordinates.
* ``ANOVAKernel(n_dims, max_order=2, base_factory=None, weights=None)`` constructs a renormalized additive/interaction kernel combining coordinate-sliced main effects and product interactions up to ``max_order``, inspired by additive/ANOVA decompositions [3]_. Unlike orthogonal ANOVA kernels or shared-lengthscale :math:`\prod_p (1 + k_p)` constructions, each branch owns independent hyperparameters and no orthogonality constraint is enforced. Consequently, the parameter count grows as :math:`O(D^{\text{max\_order}})` (e.g., 14 for :math:`D=3`, 39 for :math:`D=5`, 154 for :math:`D=10` with ``max_order=2`` and 1-parameter base kernels); for higher dimensions (:math:`D \gtrsim 8`), prefer ``max_order=1`` (purely additive, :math:`2D - 1` parameters) or a sparse ``WeightedSum`` of selected ``DimKernel`` interactions.

.. code-block:: python

   import numpy as np
   from smt.kernels import ANOVAKernel, DimKernel, Matern32, Matern52, WeightedSum
   from smt.surrogate_models import KRG

   rng = np.random.default_rng(0)
   xt = rng.uniform(-np.pi, np.pi, size=(40, 3))
   yt = np.sin(xt[:, 0]) + 7.0 * np.sin(xt[:, 1]) ** 2 + 0.1 * xt[:, 2] ** 4 * np.sin(xt[:, 0])
   xe = rng.uniform(-np.pi, np.pi, size=(200, 3))
   ye = np.sin(xe[:, 0]) + 7.0 * np.sin(xe[:, 1]) ** 2 + 0.1 * xe[:, 2] ** 4 * np.sin(xe[:, 0])

   # Additive + pairwise interaction kernel (3D Ishigami: RMSE ~1.03 vs ~2.96 for matern52)
   sm_anova = KRG(corr=ANOVAKernel(n_dims=3, max_order=2), poly="constant", n_start=2, seed=42, print_global=False)
   sm_anova.set_training_values(xt, yt)
   sm_anova.train()
   rmse_anova = np.sqrt(np.mean((sm_anova.predict_values(xe).ravel() - ye) ** 2))

   sm_std = KRG(corr="matern52", poly="constant", n_start=2, seed=42, print_global=False)
   sm_std.set_training_values(xt, yt)
   sm_std.train()
   rmse_std = np.sqrt(np.mean((sm_std.predict_values(xe).ravel() - ye) ** 2))

   # Sparse custom weighted combination of selected coordinate-sliced interactions
   k_custom = WeightedSum(
       [DimKernel(Matern32([0.5]), 0) * DimKernel(Matern52([0.5]), 2), DimKernel(Matern52([0.5]), 1)]
   )

Kriging with categorical or integer variables 
---------------------------------------------

The goal is to be able to build a model for mixed typed variables. 
This algorithm has been presented by  Garrido-Merchán and Hernández-Lobato in 2020 [2].

To incorporate integer (with order relation) and categorical variables (with no order), we used continuous relaxation.
For integer, we add a continuous dimension with the same bounds and then we round in the prediction to the closer integer.
For categorical, we add as many continuous dimensions with bounds [0,1] as possible output values for the variable and 
then we round in the prediction to the output dimension giving the greatest continuous prediction.

A special case is the use of the Gower distance to handle mixed integer variables (hence the `gower` kernel/correlation model option).
See the `MixedInteger Tutorial <https://github.com/SMTorg/smt/blob/master/tutorial/SMT_MixedInteger_application.ipynb>`_ for such usage.  

Another advanced method for categorical variables is the **Distributional Encoding (DE)** kernel, which represents categorical levels as empirical distributions of the target values. 
See :ref:`Mixed Integer and hierarchical Surrogates` for more details.

More details available in [2]_. See also :ref:`Mixed Integer and hierarchical Surrogates`.

Implementation Note: Mixed variables handling is available for all Kriging models (KRG, KPLS or KPLSK) but cannot be used with derivatives computation.

.. [1] Sacks, J. and Schiller, S. B. and Welch, W. J., Designs for computer experiments, Technometrics 31 (1) (1989) 41--47.

.. [2] E. C. Garrido-Merchan and D. Hernandez-Lobato, Dealing with categorical and integer-valued variables in Bayesian Optimization with Gaussian processes, Neurocomputing 380 (2020) 20-–35.

.. [3] N. Durrande, D. Ginsbourger, and O. Roustant, Additive Covariance Kernels for High-Dimensional Gaussian Process Modeling, Annales de la Faculte des Sciences de Toulouse : Mathematiques 21 (3) (2012) 481--499.

.. [4] N. Gonel, P. Saves, and J. Morlier, Frequency-aware Surrogate Modeling With SMT Kernels For Advanced Data Forecasting, ECCOMAS AeroBest 2025, arXiv:2507.09694.

.. [5] A. G. Wilson and R. P. Adams, Gaussian Process Kernels for Pattern Discovery and Extrapolation, Proceedings of the 30th International Conference on Machine Learning (ICML), PMLR 28 (2013) 1067--1075.

.. [6] D. Duvenaud, Automatic Model Construction with Gaussian Processes, PhD Thesis, University of Cambridge (2014).

.. [7] H. Wendland, Piecewise polynomial, positive definite and compactly supported radial functions of minimal degree, Advances in Computational Mathematics 4 (1995) 389--396; see also C. E. Rasmussen and C. K. I. Williams, Gaussian Processes for Machine Learning, MIT Press (2006), Sec. 4.2.4.

Usage
-----

Example 1
^^^^^^^^^

.. code-block:: python

  import matplotlib.pyplot as plt
  import numpy as np
  
  from smt.surrogate_models import KRG
  
  xt = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
  yt = np.array([0.0, 1.0, 1.5, 0.9, 1.0])
  
  sm = KRG(theta0=[1e-2])
  sm.set_training_values(xt, yt)
  sm.train()
  
  num = 100
  x = np.linspace(0.0, 4.0, num)
  y = sm.predict_values(x)
  # estimated variance
  s2 = sm.predict_variances(x)
  # derivative according to the first variable
  _dydx = sm.predict_derivatives(xt, 0)
  _, axs = plt.subplots(1)
  
  # add a plot with variance
  axs.plot(xt, yt, "o")
  axs.plot(x, y)
  axs.fill_between(
      np.ravel(x),
      np.ravel(y - 3 * np.sqrt(s2)),
      np.ravel(y + 3 * np.sqrt(s2)),
      color="lightgrey",
  )
  axs.set_xlabel("x")
  axs.set_ylabel("y")
  axs.legend(
      ["Training data", "Prediction", "Confidence Interval 99%"],
      loc="lower right",
  )
  
  plt.show()
  
::

  ___________________________________________________________________________
     
                                    Kriging
  ___________________________________________________________________________
     
   Problem size
     
        # training points.        : 5
     
  ___________________________________________________________________________
     
   Training
     
     Training ...
     Training - done. Time (sec):  0.0664966
  ___________________________________________________________________________
     
   Evaluation
     
        # eval points. : 100
     
     Predicting ...
     Predicting - done. Time (sec):  0.0000000
     
     Prediction time/pt. (sec) :  0.0000000
     
  ___________________________________________________________________________
     
   Evaluation
     
        # eval points. : 5
     
     Predicting ...
     Predicting - done. Time (sec):  0.0000000
     
     Prediction time/pt. (sec) :  0.0000000
     
  
.. figure:: krg_Test_test_krg.png
  :scale: 80 %
  :align: center

Example 2 with mixed variables
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

  import matplotlib.pyplot as plt
  import numpy as np
  
  from smt.applications.mixed_integer import MixedIntegerKrigingModel
  from smt.design_space import (
      DesignSpace,
      IntegerVariable,
  )
  from smt.surrogate_models import KRG
  
  xt = np.array([0.0, 2.0, 3.0])
  yt = np.array([0.0, 1.5, 0.9])
  
  design_space = DesignSpace(
      [
          IntegerVariable(0, 4),
      ]
  )
  sm = MixedIntegerKrigingModel(
      surrogate=KRG(design_space=design_space, theta0=[1e-2], hyper_opt="Cobyla")
  )
  sm.set_training_values(xt, yt)
  sm.train()
  
  num = 500
  x = np.linspace(0.0, 4.0, num)
  y = sm.predict_values(x)
  # estimated variance
  s2 = sm.predict_variances(x)
  
  fig, axs = plt.subplots(1)
  axs.plot(xt, yt, "o")
  axs.plot(x, y)
  axs.fill_between(
      np.ravel(x),
      np.ravel(y - 3 * np.sqrt(s2)),
      np.ravel(y + 3 * np.sqrt(s2)),
      color="lightgrey",
  )
  axs.set_xlabel("x")
  axs.set_ylabel("y")
  axs.legend(
      ["Training data", "Prediction", "Confidence Interval 99%"],
      loc="lower right",
  )
  
  plt.show()
  
::

  ___________________________________________________________________________
     
                              MixedIntegerKriging
  ___________________________________________________________________________
     
   Problem size
     
        # training points.        : 3
     
  ___________________________________________________________________________
     
   Training
     
     Training ...
     Training - done. Time (sec):  0.4050598
  ___________________________________________________________________________
     
   Evaluation
     
        # eval points. : 500
     
     Predicting ...
     Predicting - done. Time (sec):  0.0073817
     
     Prediction time/pt. (sec) :  0.0000148
     
  
.. figure:: krg_Test_test_mixed_int_krg.png
  :scale: 80 %
  :align: center

Example 3 with noisy data
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

  import matplotlib.pyplot as plt
  import numpy as np
  
  from smt.surrogate_models import KRG
  
  # defining the toy example
  def target_fun(x):
      import numpy as np
  
      return np.cos(5 * x)
  
  nobs = 50  # number of obsertvations
  xt = np.random.uniform(size=nobs)  # design points
  
  # adding a random noise to observations
  yt = target_fun(xt) + np.random.normal(scale=0.05, size=nobs)
  
  # training the model with the option eval_noise= True
  sm = KRG(eval_noise=True, hyper_opt="Cobyla")
  sm.set_training_values(xt, yt)
  sm.train()
  
  # predictions
  x = np.linspace(0, 1, 100).reshape(-1, 1)
  y = sm.predict_values(x)  # predictive mean
  var = sm.predict_variances(x)  # predictive variance
  
  # plotting predictions +- 3 std confidence intervals
  plt.rcParams["figure.figsize"] = [8, 4]
  plt.fill_between(
      np.ravel(x),
      np.ravel(y - 3 * np.sqrt(var)),
      np.ravel(y + 3 * np.sqrt(var)),
      alpha=0.2,
      label="Confidence Interval 99%",
  )
  plt.scatter(xt, yt, label="Training noisy data")
  plt.plot(x, y, label="Prediction")
  plt.plot(x, target_fun(x), label="target function")
  plt.title("Kriging model with noisy observations")
  plt.legend(loc=0)
  plt.xlabel(r"$x$")
  plt.ylabel(r"$y$")
  
::

  ___________________________________________________________________________
     
                                    Kriging
  ___________________________________________________________________________
     
   Problem size
     
        # training points.        : 50
     
  ___________________________________________________________________________
     
   Training
     
     Training ...
     Training - done. Time (sec):  0.8462408
  ___________________________________________________________________________
     
   Evaluation
     
        # eval points. : 100
     
     Predicting ...
     Predicting - done. Time (sec):  0.0009997
     
     Prediction time/pt. (sec) :  0.0000100
     
  
.. figure:: krg_Test_test_noisy_krg.png
  :scale: 80 %
  :align: center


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
  *  -  poly
     -  constant
     -  ['constant', 'linear', 'quadratic']
     -  ['str']
     -  Regression function type
  *  -  corr
     -  squar_exp
     -  ['pow_exp', 'abs_exp', 'squar_exp', 'squar_sin_exp', 'matern52', 'matern32']
     -  ['str', 'Kernel']
     -  Correlation function type
  *  -  pow_exp_power
     -  1.9
     -  None
     -  ['float']
     -  Power for the pow_exp kernel function (valid values in (0.0, 2.0]).                 This option is set automatically when corr option is squar, abs, or matern.
  *  -  categorical_kernel
     -  MixIntKernelType.CONT_RELAX
     -  [<MixIntKernelType.CONT_RELAX: 'CONT_RELAX'>, <MixIntKernelType.GOWER: 'GOWER'>, <MixIntKernelType.EXP_HOMO_HSPHERE: 'EXP_HOMO_HSPHERE'>, <MixIntKernelType.HOMO_HSPHERE: 'HOMO_HSPHERE'>, <MixIntKernelType.COMPOUND_SYMMETRY: 'COMPOUND_SYMMETRY'>, <MixIntKernelType.DIST_ENCODING: 'DIST_ENCODING'>]
     -  None
     -  The kernel to use for categorical inputs. Only for non continuous Kriging
  *  -  categorical_kernel_beta
     -  1.0
     -  None
     -  ['float', 'int']
     -  Power for the distributional encoding kernel (valid values in (0.0, 2.0]).
  *  -  hierarchical_kernel
     -  MixHrcKernelType.ALG_KERNEL
     -  [<MixHrcKernelType.ALG_KERNEL: 'ALG_KERNEL'>, <MixHrcKernelType.ARC_KERNEL: 'ARC_KERNEL'>]
     -  None
     -  The kernel to use for mixed hierarchical inputs. Only for non continuous Kriging
  *  -  nugget
     -  2.220446049250313e-14
     -  None
     -  ['float']
     -  a jitter for numerical stability
  *  -  theta0
     -  [0.01]
     -  None
     -  ['list', 'ndarray']
     -  Initial hyperparameters
  *  -  theta_bounds
     -  [1e-06, 20.0]
     -  None
     -  ['list', 'ndarray']
     -  bounds for hyperparameters
  *  -  hyper_opt
     -  TNC
     -  ['Cobyla', 'TNC', 'NoOp']
     -  None
     -  Optimiser for hyperparameters optimisation
  *  -  eval_noise
     -  False
     -  [True, False]
     -  ['bool']
     -  noise evaluation flag
  *  -  noise0
     -  [0.0]
     -  None
     -  ['list', 'ndarray']
     -  Initial noise hyperparameters
  *  -  noise_bounds
     -  [np.float64(2.220446049250313e-14), 10000000000.0]
     -  None
     -  ['list', 'ndarray']
     -  bounds for noise hyperparameters
  *  -  use_het_noise
     -  False
     -  [True, False]
     -  ['bool']
     -  heteroscedastic noise evaluation flag
  *  -  n_start
     -  10
     -  None
     -  ['int']
     -  number of optimizer runs (multistart method)
  *  -  xlimits
     -  None
     -  None
     -  ['list', 'ndarray']
     -  definition of a design space of float (continuous) variables: array-like of size nx x 2 (lower, upper bounds)
  *  -  design_space
     -  None
     -  None
     -  ['BaseDesignSpace', 'list', 'ndarray']
     -  definition of the (hierarchical) design space: use `smt.design_space.DesignSpace` as the main API. Also accepts list of float variable bounds
  *  -  is_ri
     -  False
     -  None
     -  ['bool']
     -  activate reinterpolation for noisy cases
  *  -  seed
     -  41
     -  None
     -  ['NoneType', 'int', 'Generator']
     -  Numpy Generator object or seed number which controls random draws                 for internal optim (set by default to get reproductibility)
