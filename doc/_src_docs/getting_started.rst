Getting started
===============

Prerequisites
-------------

SMT setup requires :code:`numpy`, :code:`scipy`, :code:`scikit-learn`, and :code:`pydoe` (no C/C++ compiler or :code:`Cython` is required).

Note: if you use the Anaconda Python distribution, it is best to install
the core dependencies (:code:`numpy`, :code:`scipy`, :code:`scikit-learn`)
with :code:`conda` first and then use :code:`pip` to complete the SMT installation.

Installing
----------

To install the `latest released version <https://pypi.org/project/smt/>`_ of SMT: 

:code:`pip install smt`

Or else to install the current version from the GitHub repository master:

:code:`pip install git+https://github.com/SMTOrg/smt.git@master`

If you want to contribute to SMT, see :ref:`contributing` section.

Notebooks
---------

Several notebooks are available to get up to speed with SMT:

* `General <https://github.com/SMTorg/smt/blob/master/tutorial/SMT_Tutorial.ipynb>`_
* `Handling of Noise <https://github.com/SMTorg/smt/blob/master/tutorial/Misc/SMT_Noise.ipynb>`_
* `Handling of Mixed Integer variables <https://github.com/SMTorg/smt/blob/master/tutorial/MixedInteger/SMT_MixedInteger_Engineering_applications.ipynb>`_
* `Efficient Global Optimization application <https://github.com/SMTorg/smt/blob/master/tutorial/SBO/SMT_EGO_application.ipynb>`_
* `Polynomial Chaos Expansion and UQ <https://github.com/SMTorg/smt/blob/master/tutorial/PCE/SMT_PCE_tutorial.ipynb>`_
* `Prior-Data Fitted Networks <https://github.com/SMTorg/smt/blob/master/tutorial/Misc/SMT_PFN_tutorial.ipynb>`_

Uninstalling
------------

If you want to uninstall SMT:

:code:`pip uninstall smt`
