# SPDX-FileCopyrightText: the scikits.bootstrap authors
# SPDX-License-Identifier: BSD-3-Clause
"""Whole-cluster (subject/group) bootstrap confidence intervals.

The cluster bootstrap implementation lives in :mod:`scikits.bootstrap.bootstrap`
alongside the record-wise routines; this module re-exports the cluster-level
public API for callers that prefer a dedicated module path.

See :func:`scikits.bootstrap.cluster_ci` for the main entry point and the
meaning of the ``weighting="cluster"`` (equal weight per subject) versus
``weighting="record"`` (equal weight per visit) estimands.
"""

from .bootstrap import (
    ClusterLabelsType,
    ClusterWeighting,
    cluster_ci,
    cluster_pval,
    cluster_bootstrap_ci,
    cluster_bootstrap_indices,
    cluster_bootstrap_record_indices,
    bootstrap_indices_cluster,
)

__all__ = (
    "ClusterLabelsType",
    "ClusterWeighting",
    "cluster_ci",
    "cluster_bootstrap_ci",
    "cluster_pval",
    "cluster_bootstrap_indices",
    "cluster_bootstrap_record_indices",
    "bootstrap_indices_cluster",
)
