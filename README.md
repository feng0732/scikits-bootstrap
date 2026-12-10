[![DOI](https://zenodo.org/badge/5336221.svg)](https://zenodo.org/badge/latetdoi/5336221)
[![Codecov](https://img.shields.io/codecov/c/github/cgevans/scikits-bootstrap)](https://codecov.io/gh/cgevans/scikits-bootstrap)
[![PyPI](https://img.shields.io/pypi/v/scikits-bootstrap)](https://pypi.org/project/scikits.bootstrap/)
[![GitHub release (latest SemVer)](https://img.shields.io/github/v/release/cgevans/scikits-bootstrap)](https://github.com/cgevans/scikits-bootstrap/releases)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/scikits-bootstrap)](https://pypi.org/project/scikits.bootstrap/)


Documentation: [Stable](https://scikits-bootstrap.readthedocs.io/en/stable/), [Latest](https://scikits-bootstrap.readthedocs.io/en/latest/).

scikits-bootstrap
=================

Scikits.bootstrap provides bootstrap statistics confidence interval algorithms
for Numpy/Scipy/Pandas. It originally required scipy, but no longer needs it.

It also provides an algorithm which estimates the probability that the
statistics lies satisfies some criteria, e.g., lies in some interval.

Much of the code has been written based off the descriptions from Efron
and Tibshirani's Introduction to the Bootstrap, and results should match
the results obtained from following those explanations. However, the
current ABC code is based off of the modified-BSD-licensed R port of the
Efron bootstrap code, as I do not believe I currently have a sufficient
understanding of the ABC method to write the code independently.

Please contact me (Constantine Evans <bootstrap@mb.costi.net>, or Matrix
<@cge:matrix.org>) with any questions, suggestions, vulnerabilities, or other
comments ([PGP key](https://costinet.org/new-cge-pgp.key)), or, preferably, use
Github's issue and pull requests.

If you'd like to add something, or make improvements, please keep the following
in mind:

- I'd like to keep the library as widely supported as possible, with as
  few dependencies as possible, preferably small ones.  I'm also very
  wary of anything that would break backwards compatibility, even in
  unknown ways.

- I am following semantic versioning.

- Code should be formatted with Ruff, and should have type annotations that
  work in 3.8 through the latest stable Python and PyPy3.

- Docstrings should be in Numpy format.  They should preferably include
  references for the implemented algorithms (see the current code for
  examples).

- All code should have working unit tests, preferably ones that do more
  than just testing fixed output with a fixed random seed, though given
  the non-deterministic nature of the bootstrap, good, deterministic
  tests may be difficult.  Non-deterministic tests with extremely small
  chances of failure are acceptable, but shouldn't use such large numbers
  of samples that they overly slow down the tests.

- I am a physicist, and am not very familiar with applications of the
  bootstrap for business or development statistics.  So if you'd like
  to add something for those, it would be useful to give some more
  explanation than otherwise as to how they are generally useful.

The package is licensed under the BSD 3-Clause License. It is supported
by the [Evans Foundation](https://evansfmm.org).

I don't see a particular need to cite this package, but if you want to,
please use the Zenodo DOI above, or the one appropriate for the version
you used.

Version Information
===================

-   v1.1.1: Compatibility updates for Numpy 2 (thank you @sobue-code, #38),
    replacement of pyerf with math.erf, changes to build and testing system
    (using hatch). Python 3.7 is no longer supported.

-   v1.1.0: Randomness is now generated via a numpy.random
    Generator. Anything that relied on using numpy.random.seed to obtain
    deterministic results will fail (mostly of relevance for testing).
    Seeds (or Generators) can now be passed to relevant functions with
    the `seed` argument, but note that changes in Numpy's random number
    generation means this will not give the same results that would be
    obtained using `numpy.random.seed` to set the seed in previous
    versions.

    There is a new pval function, and there are several bugfixes.

    Numba is now supported in some instances (np.average or np.mean as
    statfunction, 1-D data), using use\_numba=True. Pypy3 is also
    supported. Typing information has been added, with code passing
    `mypy --strict --allow-untyped-calls --ignore-missing-imports`, and
    tests cover 100% of the code (though many tests use fixed seeds).

    Handling of multiple data sets (tuples/etc of arrays) now can be
    specified as multi="paired" (the previous handling), where the sets
    must be of the same length, and samples are taken keeping
    corresponding points connected, or multi="independent", treating
    data sets as independent and sampling them seperately (in which case
    they may be different sizes).

-   v1.0.1: Licensing information added.

-   v1.0.0: scikits.bootstrap now uses pyerf, which means that it
    doesn't actually need scipy at all. It should work with PyPy, has
    some improved error and warning messages, and should be a bit faster
    in many cases. The old ci\_abc function has been removed: use
    method='abc' instead.

-   v0.3.3: Bug fixes. Warnings have been cleaned up, and are
    implemented for BCa when all statistic values are equal (a common
    confusion in prior versions). Related numpy warnings are now
    suppressed. Some tests on Python 2 were fixed, and the PyPI website
    link is now correct.

-   v0.3.2: This version contains various fixes to allow compatibility
    with Python 3.3. While I have not used the package extensively with
    Python 3, all tests now pass, and importing works properly. The
    compatibility changes slightly modify the output of
    bootstrap\_indexes, from a Python list to a Numpy array that can be
    iterated over in the same manner. This should only be important in
    extremely unusual situations.

Installation and Usage
======================

scikits.bootstrap is tested on Python 3.8 - 3.13, and PyPy 3. The package
can be installed using pip.

`pip install scikits.bootstrap`

Usage example for python 3.x:

    import scikits.bootstrap as boot
    import numpy as np
    boot.ci(np.random.rand(100), np.average)

Cluster bootstrap (repeated visits / grouped data)
==================================================

When several records belong to the same subject (or cluster) and are
correlated, resampling individual rows with `boot.ci` breaks the within-
cluster association. `boot.cluster_ci` instead resamples whole clusters:
each bootstrap draw selects as many clusters as there are distinct clusters,
with replacement, and every record of a selected cluster is included
together. The BCa bias correction and acceleration (leave-one-cluster-out
jackknife) and the percentile intervals all use this cluster-level sampling
distribution, and `seed` replays the exact cluster draws. The original
row-wise `boot.ci` behavior is unchanged; cluster resampling is also
available through `boot.ci(..., clusters=cluster_labels)`.

With unequal cluster sizes the unit that receives equal weight must be
chosen explicitly via `weighting`:

- `weighting="cluster"` (default): each subject/cluster counts equally,
  regardless of how many visits it has. For `np.average` this is the mean
  of the cluster means. The statistic must accept a `weights=` keyword
  (`np.average` does; `np.mean` is adapted automatically for the single
  array case).
- `weighting="record"`: each visit/record counts equally; drawn clusters
  are pooled and any ordinary record-level statistic works. Larger
  clusters contribute more records, which is the appropriate estimand when
  records are the sampling unit.

When all clusters have the same size the two weightings agree for the
mean.

    import scikits.bootstrap as boot
    import numpy as np

    subjects = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
    values = np.array([1.0, 1.1, 2.0, 2.1, 1.9, 3.0, 3.1, 2.9, 4.0, 4.2])

    # 95% BCa cluster interval, each subject weighted equally
    boot.cluster_ci(values, subjects, seed=1)

    # Record-equal weighting (pooled visits), percentile interval
    boot.cluster_ci(values, subjects, method="pi", weighting="record", seed=1)

    # The same engine via ci():
    boot.ci(values, clusters=subjects, method="pi", seed=1)

The underlying cluster-draw primitives are `boot.cluster_bootstrap_indices`
(cluster-position draws) and `boot.cluster_bootstrap_record_indices`
(expanded whole-cluster record indices). `boot.cluster_pval` provides the
cluster-bootstrap probability analogue of `boot.pval`.
