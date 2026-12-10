# SPDX-FileCopyrightText: the scikits.bootstrap authors
# SPDX-License-Identifier: BSD-3-Clause
"""Scikits.bootstrap provides bootstrap confidence interval algorithms for scipy.

It also provides an algorithm which estimates the probability that the statistics
lies satisfies some criteria, e.g. lies in some interval."""

from __future__ import absolute_import, division, print_function, annotations

from math import ceil, sqrt, erf
from typing import Sequence, cast, overload, NamedTuple, List
import sys

import numpy as np


if sys.version_info >= (3, 8):
    from typing import (
        Union,
        Literal,
        Callable,
        Any,
        Optional,
        Tuple,
        Iterable,
        Iterator,
        TYPE_CHECKING,
    )
else:  # pragma: no cover
    from typing_extensions import Literal, TYPE_CHECKING
    from typing import Union, Iterable, Any, Optional, Iterator, Callable, Tuple

import warnings

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

if sys.version_info < (3, 10):
    from typing_extensions import TypeAlias
else:
    from typing import TypeAlias


if sys.version_info < (3, 9):
    NDArrayAny: TypeAlias = np.ndarray
    NDArrayFloat: TypeAlias = np.ndarray
    NumberOrArray: TypeAlias = Union[np.number, np.ndarray]
else:
    NDArrayAny: TypeAlias = np.ndarray[Any, np.dtype[Any]]
    NDArrayFloat: TypeAlias = np.ndarray[Any, np.dtype[np.floating[Any]]]
    NumberOrArray: TypeAlias = Union[np.number[Any], np.ndarray[Any, np.dtype[Any]]]


if TYPE_CHECKING:  # pragma: no cover
    import pandas


__all__ = (
    "ci",
    "pval",
    "cluster_ci",
    "cluster_bootstrap_ci",
    "cluster_pval",
    "bootstrap_indices",
    "bootstrap_indices_independent",
    "cluster_bootstrap_indices",
    "cluster_bootstrap_record_indices",
    "bootstrap_indices_cluster",
    "subsample_indices",
    "jackknife_indices",
    "bootstrap_indices_moving_block",
)

s2 = sqrt(2)


def _ncdf_py(x: float) -> float:
    return 0.5 * (1 + erf(x / s2))


ncdf = np.vectorize(_ncdf_py, [float])


# fmt: off
def nppf(p: Union[float, NDArrayFloat]) -> NDArrayFloat:
    p = np.asarray(p)
    out = np.empty_like(p, dtype=float)
    ix1 = (p < 0.02425) & (p > 0)
    oix1 = np.sqrt(-2 * np.log(p[ix1]))
    out[ix1] = (
            (((((-7.784894002430293e-03 * oix1 - 3.223964580411365e-01) * oix1
                - 2.400758277161838e00) * oix1 - 2.549732539343734e00) * oix1
                + 4.374664141464968e00) * oix1 + 2.938163982698783e00)
            / ((((7.784695709041462e-03 * oix1 + 3.224671290700398e-01) * oix1
                 + 2.445134137142996e00) * oix1 + 3.754408661907416e00) * oix1 + 1)
        )

    ix2 = (0.02425 <= p) & (p <= 0.97575)
    oix2 = (p[ix2] - 0.5)
    sq = oix2 * oix2
    out[ix2] = (
            (((((-3.969683028665376e01 * sq + 2.209460984245205e02) * sq
                - 2.759285104469687e02) * sq + 1.383577518672690e02) * sq
                - 3.066479806614716e01) * sq + 2.506628277459239e00) * oix2
        ) / (((((-5.447609879822406e01 * sq + 1.615858368580409e02) * sq
                - 1.556989798598866e02) * sq + 6.680131188771972e01) * sq
                - 1.328068155288572e01) * sq + 1)

    ix3 = (p > 0.97575) & (p < 1)
    oix3 = np.sqrt(-2 * np.log(1 - p[ix3]))
    out[ix3] = -(
            (((((-7.784894002430293e-03 * oix3 - 3.223964580411365e-01) * oix3
                - 2.400758277161838e00) * oix3 - 2.549732539343734e00) * oix3
                + 4.374664141464968e00) * oix3 + 2.938163982698783e00)
            / ((((7.784695709041462e-03 * oix3 + 3.224671290700398e-01) * oix3
                 + 2.445134137142996e00) * oix3 + 3.754408661907416e00) * oix3 + 1)
        )
    out[p == 0] = -np.inf
    out[p == 1] = np.inf

    return out
# fmt: on

__version__ = "1.1.0"


class InstabilityWarning(UserWarning):
    """Issued when results may be unstable."""


# On import, make sure that InstabilityWarnings are not filtered out.
warnings.simplefilter("always", InstabilityWarning)

StatFunction = Callable[..., Any]

StatFunctionWithWeights = StatFunction

# class StatFunctionWithWeights(Protocol):
#    def __call__(self, *args: Any, weights: NDArrayAny = None) -> Any:
#        ...

DataType = Union[
    Tuple[Union[NDArrayAny, Sequence[Any]], ...],
    NDArrayAny,
    "pandas.Series",
]
SeedType = Union[
    None,
    int,
    NDArrayAny,
    np.random.SeedSequence,
    np.random.BitGenerator,
    np.random.Generator,
]
ClusterLabelsType = Union[NDArrayAny, Sequence[Any], "pandas.Series"]
ClusterWeighting = Literal["cluster", "record"]

# Sentinel used to tell apart "weighting was not supplied" from an explicit
# default, so the ``weighting`` / ``cluster_weighting`` aliases can coexist.
_UNSET: Any = object()


def _normalize_cluster_weighting(weighting: Any) -> ClusterWeighting:
    """Normalize the cluster-weighting selector to ``"cluster"`` or ``"record"``.

    ``"cluster"`` gives every sampled cluster (subject) equal total weight,
    regardless of how many records it contains; ``"record"`` gives every
    sampled record (visit) equal weight, so larger clusters contribute more.
    A boolean is accepted with ``True`` meaning cluster-equal weighting.
    """
    if isinstance(weighting, bool):
        return "cluster" if weighting else "record"
    if isinstance(weighting, (int, np.integer)):
        return "cluster" if int(weighting) != 0 else "record"
    if isinstance(weighting, str):
        key = weighting.strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "cluster": "cluster",
            "clusters": "cluster",
            "cluster_equal": "cluster",
            "equal_cluster": "cluster",
            "cluster_equal_weight": "cluster",
            "cluster_equal_weighting": "cluster",
            "cluster_weighted": "cluster",
            "cluster_weights": "cluster",
            "by_cluster": "cluster",
            "per_cluster": "cluster",
            "subject": "cluster",
            "subjects": "cluster",
            "by_subject": "cluster",
            "group": "cluster",
            "groups": "cluster",
            "equal_group": "cluster",
            "group_equal": "cluster",
            "record": "record",
            "records": "record",
            "record_equal": "record",
            "equal_record": "record",
            "record_equal_weight": "record",
            "record_equal_weighting": "record",
            "record_weighted": "record",
            "record_weights": "record",
            "by_record": "record",
            "per_record": "record",
            "observation": "record",
            "observations": "record",
            "observation_equal": "record",
            "row": "record",
            "rows": "record",
            "equal_rows": "record",
        }
        if key in aliases:
            return cast(ClusterWeighting, aliases[key])
        if (
            key.startswith("cluster")
            or key.startswith("subject")
            or key.startswith("group")
        ):
            return "cluster"
        if key.startswith(("record", "observation", "row")):
            return "record"
    raise ValueError(
        "Invalid cluster weighting {!r}. Expected 'cluster' (each subject/cluster "
        "weighted equally) or 'record' (each visit/record weighted equally).".format(
            weighting
        )
    )


def _ci_endpoints(
    stat: NDArrayAny,
    alphas: NDArrayFloat,
    output: Literal["lowhigh", "errorbar"],
    center: Any,
) -> NDArrayAny:
    """Select interval endpoints from a sorted bootstrap distribution.

    Shared by the record-wise :func:`ci` path and the cluster path so that
    percentile indexing, instability warnings and ``errorbar`` formatting
    behave identically.  ``stat`` must already be sorted along axis 0.
    """
    n_samples = stat.shape[0]

    nvals: NDArrayAny = np.round((n_samples - 1) * alphas)

    oldnperr = np.seterr(invalid="ignore")
    if np.any(np.isnan(nvals)):
        warnings.warn(
            "Some values were NaN; results are probably unstable "
            + "(all values were probably equal)",
            InstabilityWarning,
            stacklevel=3,
        )
    if np.any(nvals == 0) or np.any(nvals == n_samples - 1):
        warnings.warn(
            "Some values used extremal samples; " + "results are probably unstable.",
            InstabilityWarning,
            stacklevel=3,
        )
    elif np.any(nvals < 10) or np.any(nvals >= n_samples - 10):
        warnings.warn(
            "Some values used top 10 low/high samples; " + "results may be unstable.",
            InstabilityWarning,
            stacklevel=3,
        )
    np.seterr(**oldnperr)

    nvals = np.nan_to_num(nvals).astype("int")

    if output == "lowhigh":
        if nvals.ndim == 1:
            # All nvals are the same. Simple broadcasting
            out: NDArrayAny = stat[nvals]
        else:
            # Nvals are different for each data point. Not simple broadcasting.
            # Each set of nvals along axis 0 corresponds to the data at the same
            # point in other axes.
            out = stat[(nvals, np.indices(nvals.shape)[1:].squeeze())]
    elif output == "errorbar":
        if nvals.ndim == 1:
            out = np.abs(center - stat[nvals])[np.newaxis].T
        else:
            out = np.abs(
                center - stat[(nvals, np.indices(nvals.shape)[1:])]
            ).T.squeeze()
    else:
        raise ValueError("Output option {0} is not supported.".format(output))

    return out


@overload
def ci(
    data: DataType,
    statfunction: Optional[StatFunctionWithWeights] = None,
    alpha: Union[float, Iterable[float]] = 0.05,
    n_samples: int = 10000,
    *,
    method: Literal["abc"],
    output: Literal["lowhigh", "errorbar"] = "lowhigh",
    epsilon: float = 0.001,
    multi: Union[None, bool, Literal["independent"], Literal["paired"]] = None,
    return_dist: Literal[True],
    seed: SeedType = None,
    use_numba: bool = False,
    clusters: Optional[ClusterLabelsType] = None,
    weighting: Union[str, ClusterWeighting] = "cluster",
    groups: Optional[ClusterLabelsType] = None,
    group: Optional[ClusterLabelsType] = None,
    cluster_ids: Optional[ClusterLabelsType] = None,
    cluster_id: Optional[ClusterLabelsType] = None,
    subjects: Optional[ClusterLabelsType] = None,
    cluster: Optional[ClusterLabelsType] = None,
) -> "Tuple[NDArrayAny, NDArrayAny]": ...


@overload
def ci(
    data: DataType,
    statfunction: Optional[StatFunctionWithWeights] = None,
    alpha: Union[float, Iterable[float]] = 0.05,
    n_samples: int = 10000,
    *,
    method: Literal["abc"],
    output: Literal["lowhigh", "errorbar"] = "lowhigh",
    epsilon: float = 0.001,
    multi: Union[None, bool, Literal["independent"], Literal["paired"]] = None,
    return_dist: Literal[False] = False,
    seed: SeedType = None,
    use_numba: bool = False,
    clusters: Optional[ClusterLabelsType] = None,
    weighting: Union[str, ClusterWeighting] = "cluster",
    groups: Optional[ClusterLabelsType] = None,
    group: Optional[ClusterLabelsType] = None,
    cluster_ids: Optional[ClusterLabelsType] = None,
    cluster_id: Optional[ClusterLabelsType] = None,
    subjects: Optional[ClusterLabelsType] = None,
    cluster: Optional[ClusterLabelsType] = None,
) -> NDArrayAny: ...


@overload
def ci(
    data: DataType,
    statfunction: Optional[StatFunction] = None,
    alpha: Union[float, Iterable[float]] = 0.05,
    n_samples: int = 10000,
    method: Literal["pi", "bca"] = "bca",
    output: Literal["lowhigh", "errorbar"] = "lowhigh",
    epsilon: float = 0.001,
    multi: Union[None, bool, Literal["independent"], Literal["paired"]] = None,
    *,
    return_dist: Literal[True],
    seed: SeedType = None,
    use_numba: bool = False,
    clusters: Optional[ClusterLabelsType] = None,
    weighting: Union[str, ClusterWeighting] = "cluster",
    groups: Optional[ClusterLabelsType] = None,
    group: Optional[ClusterLabelsType] = None,
    cluster_ids: Optional[ClusterLabelsType] = None,
    cluster_id: Optional[ClusterLabelsType] = None,
    subjects: Optional[ClusterLabelsType] = None,
    cluster: Optional[ClusterLabelsType] = None,
) -> Tuple[NDArrayAny, NDArrayAny]: ...


@overload
def ci(
    data: DataType,
    statfunction: Optional[StatFunction] = None,
    alpha: Union[float, Iterable[float]] = 0.05,
    n_samples: int = 10000,
    method: Literal["pi", "bca"] = "bca",
    output: Literal["lowhigh", "errorbar"] = "lowhigh",
    epsilon: float = 0.001,
    multi: Union[None, bool, Literal["independent"], Literal["paired"]] = None,
    return_dist: Literal[False] = False,
    seed: SeedType = None,
    use_numba: bool = False,
    clusters: Optional[ClusterLabelsType] = None,
    weighting: Union[str, ClusterWeighting] = "cluster",
    groups: Optional[ClusterLabelsType] = None,
    group: Optional[ClusterLabelsType] = None,
    cluster_ids: Optional[ClusterLabelsType] = None,
    cluster_id: Optional[ClusterLabelsType] = None,
    subjects: Optional[ClusterLabelsType] = None,
    cluster: Optional[ClusterLabelsType] = None,
) -> NDArrayAny: ...


def ci(
    data: DataType,
    statfunction: Optional[Union[StatFunctionWithWeights, StatFunction]] = None,
    alpha: Union[float, Iterable[float]] = 0.05,
    n_samples: int = 10000,
    method: Literal["pi", "bca", "abc"] = "bca",
    output: Literal["lowhigh", "errorbar"] = "lowhigh",
    epsilon: float = 0.001,
    multi: Union[None, bool, Literal["independent"], Literal["paired"]] = None,
    return_dist: Literal[False, True] = False,
    seed: SeedType = None,
    use_numba: bool = False,
    clusters: Optional[ClusterLabelsType] = None,
    weighting: Union[str, ClusterWeighting] = "cluster",
    groups: Optional[ClusterLabelsType] = None,
    group: Optional[ClusterLabelsType] = None,
    cluster_ids: Optional[ClusterLabelsType] = None,
    cluster_id: Optional[ClusterLabelsType] = None,
    subjects: Optional[ClusterLabelsType] = None,
    cluster: Optional[ClusterLabelsType] = None,
) -> Union[
    NDArrayAny,
    Tuple[NDArrayAny, NDArrayAny],
]:
    """
    Given a set of data ``data``, and a statistics function ``statfunction`` that
    applies to that data, computes the bootstrap confidence interval for
    ``statfunction`` on that data. Data points are assumed to be delineated by
    axis 0.

    Parameters
    ----------
    data: array_like, shape (N, ...) OR tuple of array_like all with shape (N, ...)
        Input data. Data points are assumed to be delineated by axis 0. Beyond this,
        the shape doesn't matter, so long as ``statfunction`` can be applied to the
        array. If a tuple of array_likes is passed, then samples from each array (along
        axis 0) are passed in order as separate parameters to the statfunction. The
        type of data (single array or tuple of arrays) can be explicitly specified
        by the multi parameter.
    statfunction: function (data, weights=(weights, optional)) -> value
        This function should accept samples of data from ``data``. It is applied
        to these samples individually.

        If using the ABC method, the function _must_ accept a named ``weights``
        parameter which will be an array_like with weights for each sample, and
        must return a _weighted_ result. Otherwise this parameter is not used
        or required. Note that numpy's np.average accepts this. (default=np.average)
    alpha: float or iterable, optional
        The percentiles to use for the confidence interval (default=0.05). If this
        is a float, the returned values are (alpha/2, 1-alpha/2) percentile confidence
        intervals. If it is an iterable, alpha is assumed to be an iterable of
        each desired percentile.
    n_samples: float, optional
        The number of bootstrap samples to use (default=10_000)
    method: string, optional
        The method to use: one of 'pi', 'bca', or 'abc' (default='bca')
    output: string, optional
        The format of the output. 'lowhigh' gives low and high confidence interval
        values. 'errorbar' gives transposed abs(value-confidence interval value) values
        that are suitable for use with matplotlib's errorbar function. (default='lowhigh')
    epsilon: float, optional (only for ABC method)
        The step size for finite difference calculations in the ABC method. Ignored for
        all other methods. (default=0.001)
    multi: boolean or string, optional
        If False, assume data is a single array. If True or "paired",
        assume data is a tuple/other iterable of arrays of the same length that
        should be sampled together (eg, values in each array at a particular index are
        linked in some way). If None, "paired" is used if data is an actual
        tuple, and False otherwise.  If "independent", sample the tuple of arrays separately.
        For True/"paired", each array must be the same length. (default=None)

        An example of a situation where True/"paired" might be useful is if you have
        an array of x points and an array of y points, and want confidence intervals
        on a linear fit, eg `boot.ci((x,y), lambda a,b: np.polyfit(a,b,1), multi="paired").
        In this case, the statistic function needs to have samples that preserve the links
        between values in x and y in order for the fit to make sense.  This is equivalent
        to running boot.ci on an Nx2 array.

        An example of where "independent" might be useful is if you have an array of values
        x and an array of values y, and you want a confidence interval for the difference
        of the averages of the values in each, eg
        `boot.ci((x,y), lambda a,b: np.average(a)-np.average(b), multi="independent")` .
        Here, you don't care about maintaining the link between each value in x and y, and
        treat them separately.  This is equivalent to taking bootstrap samples of x and
        y separately, and then running the statistic function on those bootstrap samples.
    return_dist: boolean, optional
        Whether to return the bootstrap distribution along with the confidence
        intervals. Defaults to ``False``.  Note that, as the 'abc' method does not actually
        calculate the bootstrap distribution, `method='abc'` conflicts with `return_dist=True` .

    Returns
    -------
    confidences: tuple of floats
        The confidence percentiles specified by alpha
    stat: array
        Bootstrap distribution. Returned only if ``return_dist=True``.

    Calculation Methods
    -------------------
    'pi': Percentile Interval (Efron 13.3)
        The percentile interval method simply returns the 100*alphath bootstrap
        sample's values for the statistic. This is an extremely simple method of
        confidence interval calculation. However, it has several disadvantages
        compared to the bias-corrected accelerated method, which is the default.
    'bca': Bias-Corrected Accelerated (BCa) Non-Parametric (Efron 14.3) (default)
        This method is much more complex to explain. However, it gives considerably
        better results, and is generally recommended for normal situations. Note
        that in cases where the statistic is smooth, and can be expressed with
        weights, the ABC method will give approximated results much, much faster.
        Note that in a case where the statfunction results in equal output for every
        bootstrap sample, the BCa confidence interval is technically undefined, as
        the acceleration value is undefined. To match the percentile interval method
        and give reasonable output, the implementation of this method returns a
        confidence interval of zero width using the 0th bootstrap sample in this
        case, and warns the user.
    'abc': Approximate Bootstrap Confidence (Efron 14.4, 22.6)
        This method provides approximated bootstrap confidence intervals without
        actually taking bootstrap samples. This requires that the statistic be
        smooth, and allow for weighting of individual points with a weights=
        parameter (note that np.average allows this). This is _much_ faster
        than all other methods for situations where it can be used.

    Examples
    --------
    To calculate the confidence intervals for the mean of some numbers:

    >> boot.ci( np.randn(100), np.average )

    Given some data points in arrays x and y calculate the confidence intervals
    for all linear regression coefficients simultaneously:

    >> boot.ci( (x,y), scipy.stats.linregress )

    References
    ----------
    Efron, An Introduction to the Bootstrap. Chapman & Hall 1993
    """

    # Cluster (whole-subject) resampling is a separate sampling distribution;
    # route to the dedicated engine whenever cluster labels are supplied.  The
    # original record-wise path below is untouched when no clusters are given.
    cluster_labels = _resolve_cluster_labels(
        clusters, groups, group, cluster_ids, cluster_id, subjects, cluster
    )
    if cluster_labels is not None:
        if use_numba:
            raise NotImplementedError(
                "Numba acceleration is not implemented for cluster bootstrap."
            )
        if multi == "independent":
            raise ValueError(
                "multi='independent' cannot be combined with cluster resampling: "
                "cluster labels link the rows of every data array."
            )
        return cluster_ci(
            data,
            cluster_labels,
            statfunction=statfunction,
            alpha=alpha,
            n_samples=n_samples,
            method=method,
            output=output,
            weighting=weighting,
            return_dist=return_dist,
            seed=seed,
        )

    # Deal with the alpha values
    if isinstance(alpha, Iterable):
        alphas: "NDArrayFloat" = np.array(alpha)
    else:
        alphas = np.array([alpha / 2, 1 - alpha / 2])

    # Create a new rng instance
    rng = np.random.default_rng(seed=seed)

    # Actually check multi value:
    if multi not in [False, True, None, "independent", "paired"]:
        raise ValueError("Value `{}` for multi is not recognized.".format(multi))

    if multi is None:
        multi = bool(isinstance(data, tuple))

    # Ensure that the data is actually an array. This isn't nice to pandas,
    # but pandas seems much much slower and the indices become a problem.
    if multi and isinstance(data, Iterable):
        tdata: Tuple[NDArrayAny, ...] = tuple(np.array(x) for x in data)
        lengths = [x.shape[0] for x in tdata]
        if (len(np.unique(lengths)) > 1) and multi != "independent":
            raise ValueError(
                "Data arrays have differing lengths {}, and ".format(lengths)
                + "multi is not set to 'independent'."
            )
    else:
        tdata = (np.array(data),)

    if statfunction is None:
        statfunction = np.average
    elif not callable(statfunction):
        # Ensure that the statfunction is actually a callable, handling
        # the confusion where someone passes a *return value* of a function
        # rather than a function.
        raise TypeError(
            "statfunction {} is not callable.  If you tried ".format(statfunction)
            + "calling a function with arguments here, for example, by using "
            + "statfunction=myfunction(data, arg), then you probably need "
            + "to wrap your function in a lambda, eg, as "
            + "statfunction=(lambda data: myfunction(data, arg)). "
            + "If your function doesn't need any arguments other than the data, "
            + "you can alternatively use statfunction=myfunction (without "
            + "parentheses."
        )

    assert statfunction is not None

    if method == "abc":
        if return_dist:
            raise ValueError(
                "The ABC method is being used, but return_dist=True. The distribution cannot be"
                + "returned in this case, because the ABC method doesn't actually calculate it."
            )
        return _ci_abc(
            tdata,
            statfunction,
            epsilon,
            alphas,
            output,
            multi,
        )

    if multi != "independent":
        if (
            statfunction in (np.average, np.mean)
            and len(tdata) == 1
            and NUMBA_AVAILABLE
            and use_numba
        ):
            # FIXME: better than nothing for now
            numba_seed = int(rng.integers(1_000_000))
            # Numba doesn't support generators.
            stat = _calculate_boostrap_mean_stat(tdata[0], n_samples, seed=numba_seed)
        elif use_numba:
            raise ValueError("Numba can't be used with these values currently.")
        else:
            bootindices = bootstrap_indices(tdata[0], n_samples, seed=rng)
            stat = np.array(
                [statfunction(*(x[indices] for x in tdata)) for indices in bootindices]  # type: ignore
            )
    else:
        if use_numba:
            raise NotImplementedError(
                "Numba for independent data is not implemented, because the numba code does not support >1d data yet"
            )
        bootindices_ind = bootstrap_indices_independent(tdata, n_samples, seed=rng)
        stat = np.array(
            [
                statfunction(*(x[i] for x, i in zip(tdata, indices)))  # type: ignore
                for indices in bootindices_ind
            ]
        )
    stat.sort(axis=0)

    if method == "pi":  # Percentile Interval Method
        avals = alphas
    elif method == "bca":  # Bias-Corrected Accelerated Method
        avals = _avals_bca(
            tdata, statfunction, stat, alphas, n_samples, multi, use_numba=use_numba
        )
    else:
        raise ValueError("Method {0} is not supported.".format(method))

    center: Any = cast(StatFunction, statfunction)(*tdata)
    out = _ci_endpoints(stat, avals, output, center)

    if return_dist:
        return out, stat
    else:
        return out


def _ci_abc(
    tdata: Tuple[NDArrayAny, ...],
    statfunction: StatFunctionWithWeights,
    epsilon: float,
    alphas: NDArrayAny,
    output: Literal["lowhigh", "errorbar"],
    multi: Union[bool, Literal["independent", "paired"]],
) -> NDArrayAny:
    if multi == "independent":
        raise NotImplementedError(
            "multi='independent' is not currently supported for ABC."
        )
    n = tdata[0].shape[0] * 1.0
    nn = tdata[0].shape[0]

    Imatrix = np.identity(nn)
    ep = epsilon / n * 1.0
    p0 = np.repeat(1.0 / n, nn)

    try:
        t0 = statfunction(*tdata, weights=p0)
    except TypeError as e:
        raise TypeError("statfunction does not accept correct arguments for ABC") from e

    di_full: "NDArrayAny" = Imatrix - p0
    tp: NDArrayAny = np.fromiter(
        (statfunction(*tdata, weights=p0 + ep * di) for di in di_full), dtype=float
    )
    tm: NDArrayAny = np.fromiter(
        (statfunction(*tdata, weights=p0 - ep * di) for di in di_full), dtype=float
    )
    t1 = (tp - tm) / (2 * ep)
    t2 = (tp - 2 * t0 + tm) / ep**2

    sighat = np.sqrt(np.sum(t1**2)) / n
    a = (np.sum(t1**3)) / (6 * n**3 * sighat**3)
    delta = t1 / (n**2 * sighat)
    cq = (
        statfunction(*tdata, weights=p0 + ep * delta)
        - 2 * t0
        + statfunction(*tdata, weights=p0 - ep * delta)
    ) / (2 * sighat * ep**2)
    bhat = np.sum(t2) / (2 * n**2)
    curv = bhat / sighat - cq
    z0 = nppf(2 * ncdf(a) * ncdf(-curv))
    Z = z0 + nppf(alphas)
    za = Z / (1 - a * Z) ** 2
    # stan = t0 + sighat * nppf(alphas)
    abc: "NDArrayAny" = np.zeros_like(alphas)
    for i in range(0, len(alphas)):
        abc[i] = statfunction(*tdata, weights=p0 + za[i] * delta)

    if output == "lowhigh":
        return abc
    elif output == "errorbar":
        return cast(
            NDArrayAny,
            abs(abc - statfunction(*tdata))[np.newaxis].T,
        )

    raise ValueError("Output option {0} is not supported.".format(output))


def _avals_bca(
    tdata: Tuple[NDArrayAny, ...],
    statfunction: StatFunction,
    stat: NDArrayAny,
    alphas: NDArrayAny,
    n_samples: int,
    multi: Union[bool, Literal["paired"], Literal["independent"]],
    use_numba: bool = False,
) -> NDArrayAny:
    # The value of the statistic function applied just to the actual data.
    ostat = statfunction(*tdata)

    # The bias correction value.
    z0 = nppf((1.0 * np.sum(stat < ostat, axis=0)) / n_samples)

    # Statistics of the jackknife distribution
    if multi != "independent":
        if (
            statfunction in (np.average, np.mean)
            and len(tdata) == 1
            and NUMBA_AVAILABLE
            and use_numba
        ):
            jstat = _calculate_jackknife_mean_stat(tdata[0]).tolist()
        else:
            jstat = []
            for i in np.arange(0, len(tdata[0])):
                jstat.append(
                    statfunction(*(np.concatenate((x[:i], x[i + 1 :])) for x in tdata))
                )
    else:
        jackindices = jackknife_indices_independent(tdata)
        jstat = np.array(
            [
                statfunction(*(x[i] for x, i in zip(tdata, indices)))
                for indices in jackindices
            ]
        )

    jmean = np.mean(jstat, axis=0)
    # Temporarily kill numpy warnings:
    oldnperr = np.seterr(invalid="ignore")
    # Acceleration value
    a = np.sum((jmean - jstat) ** 3, axis=0) / (
        6.0 * np.sum((jmean - jstat) ** 2, axis=0) ** 1.5
    )
    if np.any(np.isnan(a)):
        a = np.atleast_1d(a)
        nanind = np.nonzero(np.isnan(a))
        warnings.warn(
            "BCa acceleration values for indices {} were undefined. \
Statistic values were likely all equal. Affected CI will \
be inaccurate.".format(nanind),
            InstabilityWarning,
            stacklevel=2,
        )

    zs = z0 + nppf(alphas).reshape(alphas.shape + (1,) * z0.ndim)

    avals: NDArrayAny = ncdf(z0 + zs / (1 - a * zs))
    np.seterr(**oldnperr)

    return avals


if NUMBA_AVAILABLE:
    # These are excluded from coverage because they are run through Numba
    # and coverage.py won't notice that.

    @njit(parallel=True, fastmath=True)  # type: ignore
    def _calculate_jackknife_mean_stat(
        data: NDArrayAny,
    ) -> NDArrayAny:  # pragma: no cover
        n = data.shape[0]
        jstat = np.zeros(n)
        sum = data.sum()
        for i in prange(n):
            # Alternative solution, which can be used when we want use custom stat function
            # jstat[i] = np.concatenate((data[:i], data[i+1:])).mean()
            jstat[i] = (sum - data[i]) / (n - 1)
        return jstat

    @njit(parallel=True, fastmath=True)  # type: ignore
    def _calculate_boostrap_mean_stat(
        data: NDArrayAny,
        n_samples: int,
        seed: Optional[int] = None,
    ) -> NDArrayAny:  # pragma: no cover
        n = data.shape[0]
        stat = np.zeros(n_samples)
        for i in prange(n_samples):
            if seed is not None:
                np.random.seed(seed + i)  # FIXME
            stat[i] = np.random.choice(data, n).mean()
        return stat


def bootstrap_indices(
    data: NDArrayAny,
    n_samples: int = 10000,
    seed: SeedType = None,
) -> Iterator[NDArrayAny]:
    """
    Given data points data, where axis 0 is considered to delineate points, return
    an generator for sets of bootstrap indices. This can be used as a list
    of bootstrap indices (with list(bootstrap_indices(data))) as well.
    """
    rng = np.random.default_rng(seed=seed)
    dlen = data.shape[0]
    for _ in range(n_samples):
        yield rng.integers(low=0, high=dlen, size=(dlen,))


def bootstrap_indices_independent(
    data: Tuple[NDArrayAny, ...],
    n_samples: int = 10000,
    seed: SeedType = None,
) -> Iterator[Tuple[NDArrayAny, ...]]:
    rng = np.random.default_rng(seed=seed)
    dlens = [x.shape[0] for x in data]
    for _ in range(n_samples):
        yield tuple(rng.integers(low=0, high=dlen, size=(dlen,)) for dlen in dlens)


def jackknife_indices(
    data: NDArrayAny,
) -> Iterator[NDArrayAny]:
    """
    Given data points data, where axis 0 is considered to delineate points, return
    a list of arrays where each array is a set of jackknife indices.

    For a given set of data Y, the jackknife sample J[i] is defined as the data set
    Y with the ith data point deleted.
    """
    base = np.arange(0, len(data))
    return (np.delete(base, i) for i in base)


def jackknife_indices_independent(
    data: Tuple[NDArrayAny, ...],
) -> Iterator[Tuple[NDArrayAny, ...]]:
    base = [np.arange(0, len(x)) for x in data]
    for i, b in enumerate(base):
        for j in base[i]:
            yield tuple(base[0:i] + [np.delete(b, j)] + base[i + 1 :])


def subsample_indices(
    data: NDArrayAny,
    n_samples: int = 1000,
    size: float = 0.5,
    seed: SeedType = None,
) -> NDArrayAny:
    """
    Given data points data, where axis 0 is considered to delineate points, return
    a list of arrays where each array is indices a subsample of the data of size
    ``size``. If size is >= 1, then it will be taken to be an absolute size. If
    size < 1, it will be taken to be a fraction of the data size. If size == -1, it
    will be taken to mean subsamples the same size as the sample (ie, permuted
    samples)
    """
    rng = np.random.default_rng(seed=seed)

    if size == -1:
        size = len(data)
    elif 0 < size < 1:
        size = int(round(size * len(data)))
    elif size < 1:
        raise ValueError("size cannot be {0}".format(size))
    elif size > len(data):
        raise ValueError(f"Size {size} is larger than data size {len(data)}.")
    base: NDArrayAny = np.tile(np.arange(len(data)), (n_samples, 1))
    for sample in base:
        rng.shuffle(sample)
    return base[:, 0 : cast(int, size)]


def bootstrap_indices_moving_block(
    data: NDArrayAny,
    n_samples: int = 10000,
    block_length: int = 3,
    wrap: bool = False,
    seed: SeedType = None,
) -> Iterator[NDArrayAny]:
    """Generate moving-block bootstrap samples.

    Given data points `data`, where axis 0 is considered to delineate points,
    return a generator for sets of bootstrap indices. This can be used as a
    list of bootstrap indices (with list(bootstrap_indices_moving_block(data))) as
    well.

    Parameters
    ----------

    n_samples [default 10000]: the number of subsamples to generate.

    block_length [default 3]: the length of block.

    wrap [default False]: if false, choose only blocks within the data, making
    the last block for data of length L start at L-block_length.  If true, choose
    blocks starting anywhere, and if they extend past the end of the data, wrap
    around to the beginning of the data again."""
    rng = np.random.default_rng(seed=seed)
    n_obs = data.shape[0]
    n_blocks = int(ceil(n_obs / block_length))
    nexts = np.repeat(np.arange(0, block_length)[None, :], n_blocks, axis=0)

    if wrap:
        last_block = n_obs
    else:
        last_block = n_obs - block_length

    for _ in range(n_samples):
        blocks = rng.integers(0, last_block, size=n_blocks)
        if not wrap:
            yield (blocks[:, None] + nexts).ravel()[:n_obs]
        else:
            yield np.mod((blocks[:, None] + nexts).ravel()[:n_obs], n_obs)


def pval(
    data: DataType,
    statfunction: StatFunction = np.average,
    compfunction: Callable[[Any], Any] = lambda s: cast(bool, s > 0),
    n_samples: int = 10000,
    multi: Optional[bool] = None,
    seed: SeedType = None,
) -> NumberOrArray:
    """
    Given a set of data ``data``, a statistics function ``statfunction`` that
    applies to that data, and the criteria function ``compfunction``, computes the
    bootstrap probability that the statistics function ``statfunction`` on that data
    satisfies the the criteria function ``compfunction``. Data points are assumed to
    be delineated by axis 0.

    Parameters
    ----------
    data: array_like, shape (N, ...) OR tuple of array_like all with shape (N, ...)
        Input data. Data points are assumed to be delineated by axis 0. Beyond this,
        the shape doesn't matter, so long as ``statfunction`` can be applied to the
        array. If a tuple of array_likes is passed, then samples from each array (along
        axis 0) are passed in order as separate parameters to the statfunction. The
        type of data (single array or tuple of arrays) can be explicitly specified
        by the multi parameter.
    statfunction: function (data, weights=(weights, optional)) -> value
        This function should accept samples of data from ``data``. It is applied
        to these samples individually.
    compfunction: function (stat) -> True or False
        This function should accept result of the statfunction computed on the samples of
        data from ``data``. It is applied to these results individually.  The default
        tests for each element of statfunction output being > 0.
    n_samples: float, optional
        The number of bootstrap samples to use (default=10_000).
    multi: boolean, optional
        If False, assume data is a single array. If True, assume data is a tuple/other
        iterable of arrays of the same length that should be sampled together. If None,
        decide based on whether the data is an actual tuple. (default=None)

    Returns
    -------
    probability: a float
        The probability that the statistics defined by the statfunction satisfies the
        criteria defined by the compfunction.

    References
    ----------
    Efron, An Introduction to the Bootstrap. Chapman & Hall 1993
    """

    rng = np.random.default_rng(seed=seed)

    if multi is None:
        multi = bool(isinstance(data, tuple))

    # Ensure that the data is actually an array. This isn't nice to pandas,
    # but pandas seems much much slower and the indices become a problem.
    if not multi:
        data = np.array(data)
        tdata: Tuple[NDArrayAny, ...] = (data,)
    else:
        tdata = tuple(np.array(x) for x in data)

    # We don't need to generate actual samples; that would take more memory.
    # Instead, we can generate just the indices, and then apply the statfun
    # to those indices.
    bootindices = bootstrap_indices(tdata[0], n_samples, seed=rng)
    stat: NDArrayAny = np.array(
        [statfunction(*(x[indices] for x in tdata)) for indices in bootindices]
    )
    stat.sort(axis=0)

    pval_stat = [compfunction(s) for s in stat]
    # print pval_stat
    return cast(
        NumberOrArray,
        np.mean(pval_stat, axis=0),
    )


# ---------------------------------------------------------------------------
# Cluster (whole-subject / grouped) bootstrap
# ---------------------------------------------------------------------------


class _ClusterStructure(NamedTuple):
    """Precomputed cluster membership for a long-format record table."""

    unique_labels: NDArrayAny
    coded: NDArrayAny
    rows: Tuple[NDArrayAny, ...]
    sizes: NDArrayAny
    k: int
    n: int


def _resolve_cluster_labels(
    *labels: Optional[ClusterLabelsType],
) -> Optional[ClusterLabelsType]:
    """Return the first non-None cluster-label argument under its common names."""
    for label in labels:
        if label is not None:
            return label
    return None


def _prepare_clusters(
    clusters: ClusterLabelsType,
    n_records: Optional[int] = None,
) -> _ClusterStructure:
    """Validate cluster labels and build the per-cluster record-index arrays.

    ``clusters`` has one entry per record along axis 0 of the data; equal
    labels identify records (e.g. repeated visits of one subject) that must
    always be resampled together.  Labels may be integers, strings or any
    other sortable array-like values.
    """
    labels = np.asarray(clusters)
    if labels.ndim != 1:
        raise ValueError(
            "Cluster labels must be a one-dimensional array with one label "
            "per record; got an array with shape {}.".format(labels.shape)
        )
    if n_records is None:
        n_records = int(labels.shape[0])
    elif labels.shape[0] != n_records:
        raise ValueError(
            "Cluster labels have {} entries but the data has {} records along "
            "axis 0; every record must belong to exactly one cluster.".format(
                labels.shape[0], n_records
            )
        )

    unique_labels, coded = np.unique(labels, return_inverse=True)
    k = int(unique_labels.shape[0])
    if k == 0:
        raise ValueError("At least one cluster is required for cluster bootstrap.")

    rows = tuple(np.flatnonzero(coded == c) for c in range(k))
    sizes = np.array([row.shape[0] for row in rows], dtype=np.intp)
    return _ClusterStructure(unique_labels, coded, rows, sizes, k, int(n_records))


def cluster_bootstrap_indices(
    clusters: ClusterLabelsType,
    n_samples: int = 10000,
    seed: SeedType = None,
) -> Iterator[NDArrayAny]:
    """Generate cluster-level bootstrap draw indices.

    Given one cluster label per record (for example a subject identifier for
    each follow-up visit), return a generator of arrays describing cluster
    bootstrap samples.  Each yielded array has length ``K``, the number of
    distinct clusters, and its entries are indices into the sorted unique
    cluster labels (``0 .. K-1``).  Draw ``j`` selects the cluster at that
    position; all records belonging to the selected cluster travel together.

    This is the cluster-level sampling distribution primitive: the same
    ``seed`` replays exactly the same sequence of cluster draws.  To obtain
    indices into the original record axis (with whole clusters expanded),
    use :func:`cluster_bootstrap_record_indices`.

    Parameters
    ----------
    clusters: array_like, shape (N,)
        Cluster (subject/group) label for each of the ``N`` records.
    n_samples: int, optional
        Number of cluster bootstrap samples to generate (default 10_000).
    seed: int, array_like, SeedSequence, BitGenerator, Generator or None
        Random seed/replay state, as for :func:`bootstrap_indices`.

    Yields
    ------
    draw: ndarray, shape (K,)
        Cluster positions drawn with replacement, one per cluster draw.
    """
    structure = _prepare_clusters(clusters)
    rng = np.random.default_rng(seed=seed)
    for _ in range(n_samples):
        yield rng.integers(low=0, high=structure.k, size=(structure.k,))


def bootstrap_indices_cluster(
    clusters: ClusterLabelsType,
    n_samples: int = 10000,
    seed: SeedType = None,
) -> Iterator[NDArrayAny]:
    """Alias for :func:`cluster_bootstrap_indices`, named like the other
    ``bootstrap_indices_*`` index generators."""
    return cluster_bootstrap_indices(clusters, n_samples=n_samples, seed=seed)


def cluster_bootstrap_record_indices(
    data: DataType,
    clusters: ClusterLabelsType,
    n_samples: int = 10000,
    seed: SeedType = None,
) -> Iterator[NDArrayAny]:
    """Generate record-axis indices for whole-cluster bootstrap samples.

    Like :func:`cluster_bootstrap_indices`, but each yielded array is the
    expanded index array into axis 0 of ``data``: for every one of the ``K``
    drawn clusters, all of its record positions are concatenated (in the
    cluster's original row order).  Cluster blocks are never split, so
    within-cluster dependence is preserved.  Because cluster sizes may differ,
    yielded arrays may have different lengths.

    Parameters
    ----------
    data: array_like or tuple of array_like
        The record table; only ``data.shape[0]`` (or the first array of a
        tuple) is used to check the label length.
    clusters: array_like, shape (N,)
        Cluster label for each record.
    n_samples: int, optional
        Number of samples (default 10_000).
    seed: seed type, optional
        Random seed/replay state.

    Yields
    ------
    indices: ndarray, shape (M,)
        Record indices with whole clusters concatenated.
    """
    if isinstance(data, tuple):
        tdata: Tuple[NDArrayAny, ...] = tuple(np.array(x) for x in data)
    else:
        tdata = (np.array(data),)
    structure = _prepare_clusters(clusters, int(tdata[0].shape[0]))
    rng = np.random.default_rng(seed=seed)
    for _ in range(n_samples):
        draws = rng.integers(low=0, high=structure.k, size=(structure.k,))
        yield np.concatenate([structure.rows[int(d)] for d in draws])


def _call_stat_with_weights(
    statfunction: StatFunction,
    args: Tuple[NDArrayAny, ...],
    weights: NDArrayFloat,
) -> Any:
    """Call ``statfunction(*args, weights=weights)`` with a helpful error.

    ``np.mean`` does not accept ``weights`` while ``np.average`` does; for the
    common single-array mean statistic we transparently use ``np.average`` so
    that cluster-equal weighting works with the library's default-style
    ``np.mean`` as well.
    """
    if statfunction is np.mean and len(args) == 1:
        return np.average(args[0], weights=weights)
    try:
        return statfunction(*args, weights=weights)
    except TypeError as exc:
        if "weights" in str(exc) or "unexpected keyword" in str(exc):
            raise TypeError(
                "Cluster weighting='cluster' requires statfunction to accept a "
                "keyword argument 'weights' and return the weighted statistic "
                "(np.average supports weights; a plain lambda such as "
                "``lambda x: np.mean(x)`` does not). Use np.average, wrap the "
                "statistic with weights support, or use weighting='record'."
            ) from exc
        raise


def _cluster_replicate_stat(
    statfunction: StatFunction,
    tdata: Tuple[NDArrayAny, ...],
    structure: _ClusterStructure,
    draws: NDArrayAny,
    weighting: ClusterWeighting,
) -> Any:
    """Evaluate the statistic on one whole-cluster bootstrap replicate.

    For ``weighting="record"`` the drawn clusters are pooled and the
    statistic is called on the pooled records directly, so every record has
    equal weight and large clusters contribute more.

    For ``weighting="cluster"`` each drawn cluster block receives per-record
    weights ``1 / (K * size_of_cluster)``; each cluster draw then has total
    weight ``1/K``, i.e. every sampled subject counts equally regardless of
    its number of visits.  The weights sum to one, matching the ABC weight
    convention.
    """
    record_index = np.concatenate([structure.rows[int(d)] for d in draws])
    args = tuple(array[record_index] for array in tdata)

    if weighting == "record":
        return statfunction(*args)

    k = structure.k
    weights = np.concatenate(
        [
            np.full(
                int(structure.sizes[int(d)]),
                1.0 / (k * int(structure.sizes[int(d)])),
                dtype=float,
            )
            for d in draws
        ]
    )
    return _call_stat_with_weights(statfunction, args, weights)


def _cluster_observed_stat(
    statfunction: StatFunction,
    tdata: Tuple[NDArrayAny, ...],
    structure: _ClusterStructure,
    weighting: ClusterWeighting,
) -> Any:
    """Evaluate the statistic on the observed data under the chosen weighting."""
    if weighting == "record":
        return statfunction(*tdata)

    weights = np.empty(structure.n, dtype=float)
    for c, row in enumerate(structure.rows):
        weights[row] = 1.0 / (structure.k * int(structure.sizes[c]))
    return _call_stat_with_weights(statfunction, tdata, weights)


def _cluster_jackknife_stats(
    statfunction: StatFunction,
    tdata: Tuple[NDArrayAny, ...],
    structure: _ClusterStructure,
    weighting: ClusterWeighting,
) -> NDArrayAny:
    """Cluster-level leave-one-cluster-out jackknife statistics.

    Each delete-one replicate removes every record of one cluster at once and
    recomputes the statistic with the same weighting semantics as the bootstrap
    distribution, so BCa acceleration follows the cluster sampling distribution.
    """
    jstat: List[Any] = []
    for leave in range(structure.k):
        kept_rows = [structure.rows[c] for c in range(structure.k) if c != leave]
        keep_index = (
            np.concatenate(kept_rows) if kept_rows else np.empty(0, dtype=np.intp)
        )
        args = tuple(array[keep_index] for array in tdata)

        if weighting == "record":
            jstat.append(statfunction(*args))
            continue

        k_kept = structure.k - 1
        weights = np.concatenate(
            [
                np.full(
                    int(structure.sizes[c]),
                    1.0 / (k_kept * int(structure.sizes[c])),
                    dtype=float,
                )
                for c in range(structure.k)
                if c != leave
            ]
        )
        jstat.append(_call_stat_with_weights(statfunction, args, weights))
    return np.asarray(jstat)


def _avals_bca_cluster(
    tdata: Tuple[NDArrayAny, ...],
    statfunction: StatFunction,
    stat: NDArrayAny,
    alphas: NDArrayFloat,
    n_samples: int,
    structure: _ClusterStructure,
    weighting: ClusterWeighting,
) -> NDArrayFloat:
    """BCa adjusted percentiles using the cluster bootstrap distribution and
    a cluster-level jackknife for the acceleration."""
    # The statistic on the actual data, under the chosen weighting.
    ostat = _cluster_observed_stat(statfunction, tdata, structure, weighting)

    # The bias correction value, from the cluster bootstrap distribution.
    z0 = nppf((1.0 * np.sum(stat < ostat, axis=0)) / n_samples)

    jstat = _cluster_jackknife_stats(statfunction, tdata, structure, weighting)

    jmean = np.mean(jstat, axis=0)
    oldnperr = np.seterr(invalid="ignore")
    # Acceleration value from leave-one-cluster-out jackknife.
    a = np.sum((jmean - jstat) ** 3, axis=0) / (
        6.0 * np.sum((jmean - jstat) ** 2, axis=0) ** 1.5
    )
    if np.any(np.isnan(a)):
        a = np.atleast_1d(a)
        nanind = np.nonzero(np.isnan(a))
        warnings.warn(
            "BCa acceleration values for clusters {} were undefined. \
Statistic values were likely all equal. Affected CI will \
be inaccurate.".format(nanind),
            InstabilityWarning,
            stacklevel=2,
        )

    zs = z0 + nppf(alphas).reshape(alphas.shape + (1,) * z0.ndim)

    avals: NDArrayFloat = ncdf(z0 + zs / (1 - a * zs))
    np.seterr(**oldnperr)

    return avals


def cluster_ci(
    data: DataType,
    clusters: Optional[ClusterLabelsType] = None,
    statfunction: Optional[StatFunctionWithWeights] = None,
    alpha: Union[float, Iterable[float]] = 0.05,
    n_samples: int = 10000,
    method: Literal["pi", "bca", "abc"] = "bca",
    output: Literal["lowhigh", "errorbar"] = "lowhigh",
    weighting: Any = _UNSET,
    return_dist: bool = False,
    seed: SeedType = None,
    use_numba: bool = False,
    groups: Optional[ClusterLabelsType] = None,
    group: Optional[ClusterLabelsType] = None,
    cluster_ids: Optional[ClusterLabelsType] = None,
    cluster_id: Optional[ClusterLabelsType] = None,
    subjects: Optional[ClusterLabelsType] = None,
    cluster: Optional[ClusterLabelsType] = None,
    cluster_weighting: Union[str, bool, None] = None,
    **extra_kwargs: Any,
) -> Union[NDArrayAny, Tuple[NDArrayAny, NDArrayAny]]:
    """Cluster bootstrap confidence interval with whole-subject resampling.

    Data are records (rows) that belong to clusters such as subjects with
    repeated follow-up visits.  Instead of resampling individual records
    (which breaks the correlation between visits of the same subject), this
    resamples whole clusters: each bootstrap draw selects ``K`` clusters with
    replacement (``K`` = number of distinct clusters), and every record of a
    selected cluster is included together and in its original order.  The
    within-cluster dependence is therefore preserved in every replicate, and
    the interval (including the BCa bias and acceleration corrections) is
    computed from this cluster-level sampling distribution; the BCa
    acceleration uses a leave-one-cluster-out jackknife.

    Two explicit statistical meanings are available via ``weighting``, and
    they do not change when cluster sizes happen to differ:

    * ``weighting="cluster"`` (default): cluster-equal-weight.  Every sampled
      cluster contributes the same total weight, so a subject with two visits
      and a subject with six visits each count once.  For ``np.average`` this
      is the mean of the cluster means.  The statistic function must accept a
      ``weights`` keyword (``np.average`` does; a plain ``lambda x:
      np.mean(x)`` does not — use ``np.average`` or a weighted wrapper).
    * ``weighting="record"``: record-equal-weight.  Drawn clusters are pooled
      and the statistic is evaluated on the pooled records, so every visit
      counts equally and larger clusters contribute more records.  Any
      ordinary record-level ``statfunction`` works.

    When all clusters have the same size the two weightings target the same
    statistic for the mean (the numerical results differ only by floating-point
    summation order).

    Parameters
    ----------
    data: array_like, shape (N, ...) OR tuple of array_like all shape (N, ...)
        The record table, delineated by axis 0.  A tuple is treated as
        paired columns of the same record table (e.g. ``(x, y)``); all
        arrays must have the same length ``N``.
    clusters: array_like, shape (N,)
        Cluster label for each record. Equal labels denote records that
        belong to the same cluster and are resampled together.  May also be
        passed via ``groups``, ``cluster_ids`` or ``subjects``.
    statfunction: function, optional
        Function applied to each bootstrap sample.  Defaults to
        ``np.average``.  For ``weighting="cluster"`` it must accept a
        ``weights`` keyword and return the weighted statistic.
    alpha: float or iterable of float, optional
        Tail probability (default 0.05, giving a 95% interval from
        ``alpha/2`` and ``1-alpha/2``) or an iterable of desired
        percentiles.
    n_samples: int, optional
        Number of cluster bootstrap samples (default 10_000).
    method: {"pi", "bca"}, optional
        Interval method: ``"pi"`` percentile interval or ``"bca"``
        bias-corrected accelerated interval with cluster-level corrections
        (default ``"bca"``).  ``"abc"`` is not supported for clusters.
    output: {"lowhigh", "errorbar"}, optional
        ``"lowhigh"`` (default) returns the interval endpoints;
        ``"errorbar"`` returns absolute deviations from the observed
        statistic for ``matplotlib.errorbar``.
    weighting: {"cluster", "record"}, optional
        Which unit receives equal weight (default ``"cluster"``).  Many
        descriptive aliases and a boolean are accepted; see
        :func:`_normalize_cluster_weighting`.  The ``cluster_weighting``
        keyword is an alias for this parameter.
    return_dist: bool, optional
        If ``True``, return ``(interval, sorted_bootstrap_distribution)``.
    seed: int, array_like, SeedSequence, BitGenerator, Generator or None
        Random state for cluster draws.  The same seed and arguments replay
        the identical cluster sampling sequence and interval.
    use_numba: bool, optional
        Not supported for cluster bootstrap; raises ``NotImplementedError``
        if ``True``.
    groups, cluster_ids, subjects: array_like, optional
        Alternative keyword names for ``clusters``.

    Returns
    -------
    confidences: ndarray
        The interval endpoints (or errorbar deviations) at the requested
        alpha(s).
    bootstrap_distribution: ndarray, optional
        The sorted cluster bootstrap distribution, returned only when
        ``return_dist=True``.

    Examples
    --------
    Repeated visits for several subjects with unequal numbers of visits::

        >>> import numpy as np
        >>> import scikits.bootstrap as boot
        >>> subjects = np.array([0, 0, 1, 1, 1, 2, 2])
        >>> values = np.array([1.0, 1.2, 3.0, 3.1, 2.9, 5.0, 5.2])
        >>> boot.cluster_ci(values, subjects, method="pi", seed=1)  # doctest: +SKIP
        array([...])

    Cluster-equal versus record-equal weighting make different estimands
    explicit when follow-up counts differ::

        >>> boot.cluster_ci(values, subjects, weighting="cluster", seed=1)  # doctest: +SKIP
        >>> boot.cluster_ci(values, subjects, weighting="record", seed=1)  # doctest: +SKIP

    The same cluster engine is reachable through :func:`ci`::

        >>> boot.ci(values, clusters=subjects, method="pi", seed=1)  # doctest: +SKIP

    References
    ----------
    Efron, B. and Tibshirani, R. J. (1993), *An Introduction to the
    Bootstrap*, Chapman & Hall.  Cluster bootstrap / block resampling for
    correlated groups; the BCa corrections are applied at the cluster level.
    """
    if use_numba:
        raise NotImplementedError(
            "Numba acceleration is not implemented for cluster bootstrap."
        )

    labels = _resolve_cluster_labels(
        clusters, groups, group, cluster_ids, cluster_id, subjects, cluster
    )
    if labels is None:
        raise TypeError(
            "cluster_ci() requires cluster labels with one label per record "
            "(identical labels mark rows of the same subject/cluster); pass "
            "them as the second positional argument or via clusters=, groups=, "
            "cluster_ids= or subjects=."
        )

    # Accept a few alternative spellings of the weighting selector and the
    # ci-only knobs that have no cluster-specific meaning.
    extra_weighting: Any = _UNSET
    for key, value in extra_kwargs.items():
        if key in (
            "weight",
            "weights",
            "weight_type",
            "weight_mode",
            "equal_weights",
            "cluster_equal_weight",
            "cluster_weights",
        ):
            if extra_weighting is not _UNSET:
                raise TypeError("Only one cluster-weighting selector may be given.")
            extra_weighting = value
        elif key == "epsilon":
            # Only used by the ABC method, which cluster bootstrap does not support.
            continue
        elif key == "multi":
            if value == "independent":
                raise ValueError(
                    "multi='independent' cannot be combined with cluster "
                    "resampling: cluster labels link the rows of every array."
                )
            # "paired"/True/None: tuple arrays are paired columns of one table.
            continue
        else:
            raise TypeError(
                "cluster_ci() got an unexpected keyword argument {!r}.".format(key)
            )

    selected_weighting: Any = "cluster"
    for candidate in (weighting, cluster_weighting, extra_weighting):
        if candidate is not _UNSET and candidate is not None:
            selected_weighting = candidate
            break
    weighting_mode = _normalize_cluster_weighting(selected_weighting)

    # Deal with the alpha values (same convention as ci).
    if isinstance(alpha, Iterable):
        alphas: NDArrayFloat = np.array(alpha, dtype=float)
    else:
        alphas = np.array([alpha / 2, 1 - alpha / 2], dtype=float)

    if isinstance(data, tuple):
        tdata: Tuple[NDArrayAny, ...] = tuple(np.array(x) for x in data)
        lengths = [x.shape[0] for x in tdata]
        if len(np.unique(lengths)) > 1:
            raise ValueError(
                "Data arrays have differing lengths {}, but cluster resampling "
                "treats each array as a column of one record table.".format(lengths)
            )
    else:
        tdata = (np.array(data),)

    structure = _prepare_clusters(labels, int(tdata[0].shape[0]))

    if statfunction is None:
        statfunction = np.average
    elif not callable(statfunction):
        raise TypeError(
            "statfunction {} is not callable.  If you tried ".format(statfunction)
            + "calling a function with arguments here, wrap it in a lambda, "
            + "eg statfunction=lambda data: myfunction(data, arg)."
        )
    assert statfunction is not None

    if method == "abc":
        raise NotImplementedError(
            "The ABC method is not supported for cluster bootstrap; use "
            "method='pi' or method='bca'."
        )
    if method not in ("pi", "bca"):
        raise ValueError("Method {0} is not supported.".format(method))
    if output not in ("lowhigh", "errorbar"):
        raise ValueError("Output option {0} is not supported.".format(output))
    if method == "bca" and structure.k < 2:
        raise ValueError(
            "BCa cluster intervals require at least 2 clusters for the "
            "leave-one-cluster-out acceleration; got {} cluster(s).".format(structure.k)
        )

    # One RNG stream drives all cluster draws; seeding replays the sequence.
    rng = np.random.default_rng(seed=seed)
    stat = np.asarray(
        [
            _cluster_replicate_stat(
                statfunction,
                tdata,
                structure,
                rng.integers(low=0, high=structure.k, size=(structure.k,)),
                weighting_mode,
            )
            for _ in range(n_samples)
        ]
    )
    stat.sort(axis=0)

    if method == "pi":  # Percentile Interval Method
        avals = alphas
    else:  # BCa with cluster-level bias and acceleration corrections
        avals = _avals_bca_cluster(
            tdata,
            statfunction,
            stat,
            alphas,
            n_samples,
            structure,
            weighting_mode,
        )

    center = _cluster_observed_stat(statfunction, tdata, structure, weighting_mode)
    out = _ci_endpoints(stat, avals, output, center)

    if return_dist:
        return out, stat
    return out


# Descriptive alias for callers that prefer the ``cluster_bootstrap_*`` naming.
cluster_bootstrap_ci = cluster_ci


def cluster_pval(
    data: DataType,
    clusters: ClusterLabelsType,
    statfunction: StatFunction = np.average,
    compfunction: Callable[[Any], Any] = lambda s: cast(bool, s > 0),
    n_samples: int = 10000,
    weighting: Union[str, ClusterWeighting] = "cluster",
    seed: SeedType = None,
) -> NumberOrArray:
    """Cluster-bootstrap probability that ``statfunction`` satisfies
    ``compfunction``, resampling whole clusters (subjects).

    The weighting semantics are the same as for :func:`cluster_ci`
    (``"cluster"`` equal cluster weight via the statistic's ``weights``
    keyword, or ``"record"`` equal record weight).  See :func:`cluster_ci`
    for details.

    Parameters
    ----------
    data: array_like or tuple of array_like
        Record table, delineated by axis 0.
    clusters: array_like, shape (N,)
        Cluster label for each record.
    statfunction: function, optional
        Statistic applied to each cluster bootstrap sample (default
        ``np.average``; must accept ``weights`` for ``weighting="cluster"``).
    compfunction: function, optional
        Predicate applied to each replicate statistic (default tests ``> 0``).
    n_samples: int, optional
        Number of cluster bootstrap samples (default 10_000).
    weighting: {"cluster", "record"}, optional
        Equal-weight unit (default ``"cluster"``).
    seed: seed type, optional
        Random replay state.

    Returns
    -------
    probability: float or ndarray
        Fraction of cluster bootstrap replicates satisfying ``compfunction``.
    """
    weighting_mode = _normalize_cluster_weighting(weighting)

    if isinstance(data, tuple):
        tdata: Tuple[NDArrayAny, ...] = tuple(np.array(x) for x in data)
    else:
        tdata = (np.array(data),)
    structure = _prepare_clusters(clusters, int(tdata[0].shape[0]))

    rng = np.random.default_rng(seed=seed)
    stat = np.asarray(
        [
            _cluster_replicate_stat(
                statfunction,
                tdata,
                structure,
                rng.integers(low=0, high=structure.k, size=(structure.k,)),
                weighting_mode,
            )
            for _ in range(n_samples)
        ]
    )

    pval_stat = [compfunction(s) for s in stat]
    return cast(NumberOrArray, np.mean(pval_stat, axis=0))
