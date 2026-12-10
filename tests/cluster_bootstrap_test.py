# SPDX-FileCopyrightText: the scikits.bootstrap authors
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for whole-cluster (subject/group) bootstrap confidence intervals."""

import warnings
from typing import Any

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

import scikits.bootstrap as boot
from scikits.bootstrap.bootstrap import (
    InstabilityWarning,
    _call_stat_with_weights,
    _cluster_jackknife_stats,
    _cluster_replicate_stat,
    _prepare_clusters,
)


def _grouped_fixture() -> "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]":
    """Unequal cluster sizes with cluster means strongly separated by size."""
    sizes = np.array([2, 3, 5, 2, 4, 6])
    effects = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    rng = np.random.default_rng(2024)
    records = []
    labels = []
    for k, size in enumerate(sizes):
        for _ in range(int(size)):
            labels.append(k)
            records.append(effects[k] + rng.normal(0.0, 0.05))
    data = np.array(records)
    groups = np.array(labels)
    cluster_means = np.array([data[groups == k].mean() for k in range(len(sizes))])
    return data, groups, sizes, cluster_means


class TestClusterIndices:
    def setup_method(self) -> None:
        self.labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
        self.seed = 1234567890

    def test_cluster_bootstrap_indices_pinned(self) -> None:
        indices = np.array(
            list(
                boot.cluster_bootstrap_indices(self.labels, n_samples=3, seed=self.seed)
            )
        )
        assert_array_equal(
            indices,
            np.array([[1, 2, 0, 0], [2, 2, 2, 3], [0, 3, 0, 0]]),
        )

    def test_alias_and_replay(self) -> None:
        a = list(
            boot.cluster_bootstrap_indices(self.labels, n_samples=5, seed=self.seed)
        )
        b = list(
            boot.bootstrap_indices_cluster(self.labels, n_samples=5, seed=self.seed)
        )
        c = list(
            boot.cluster_bootstrap_indices(self.labels, n_samples=5, seed=self.seed)
        )
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        assert all(np.array_equal(x, y) for x, y in zip(a, c))
        d = list(
            boot.cluster_bootstrap_indices(self.labels, n_samples=5, seed=self.seed + 1)
        )
        assert not all(np.array_equal(x, y) for x, y in zip(a, d))

    def test_draws_in_range_and_length(self) -> None:
        for draws in boot.cluster_bootstrap_indices(self.labels, n_samples=50, seed=3):
            assert draws.shape == (4,)
            assert np.all((draws >= 0) & (draws < 4))

    def test_string_labels(self) -> None:
        labels = np.array(["a", "a", "b", "b", "b", "c"])
        indices = list(boot.cluster_bootstrap_indices(labels, n_samples=10, seed=1))
        assert indices[0].shape == (3,)
        assert all(np.all((i >= 0) & (i < 3)) for i in indices)

    def test_record_indices_match_draw_expansion(self) -> None:
        labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
        data = np.arange(len(labels))
        cluster_rows = [np.where(labels == k)[0] for k in range(4)]
        draws = list(boot.cluster_bootstrap_indices(labels, n_samples=3, seed=9))
        records = list(
            boot.cluster_bootstrap_record_indices(data, labels, n_samples=3, seed=9)
        )
        for draw, rec in zip(draws, records):
            expected = np.concatenate([cluster_rows[int(d)] for d in draw])
            assert_array_equal(rec, expected)

    def test_record_indices_always_whole_clusters(self) -> None:
        sizes = [2, 4, 3, 5]
        labels = np.concatenate([np.full(s, k) for k, s in enumerate(sizes)])
        data = np.arange(len(labels))
        cluster_rows = [np.where(labels == k)[0] for k in range(4)]
        for rec in boot.cluster_bootstrap_record_indices(
            data, labels, n_samples=100, seed=5
        ):
            # The yielded array must partition into exactly K contiguous
            # blocks, each being one complete cluster's row indices.
            pos = 0
            blocks = []
            for _ in range(4):
                matched = None
                for k, rows in enumerate(cluster_rows):
                    block_len = len(rows)
                    if pos + block_len <= len(rec) and np.array_equal(
                        rec[pos : pos + block_len], rows
                    ):
                        matched = k
                        break
                assert matched is not None
                blocks.append(matched)
                pos += len(cluster_rows[matched])
            assert pos == len(rec)
            assert len(blocks) == 4

    def test_record_indices_length_mismatch(self) -> None:
        with pytest.raises(ValueError, match="Cluster labels have"):
            list(
                boot.cluster_bootstrap_record_indices(
                    np.arange(5), np.array([0, 0, 1, 1]), n_samples=1
                )
            )

    def test_labels_must_be_1d(self) -> None:
        with pytest.raises(ValueError, match="one-dimensional"):
            list(
                boot.cluster_bootstrap_indices(
                    np.array([[0, 0], [1, 1], [2, 2]]), n_samples=1
                )
            )

    def test_record_indices_with_tuple_data(self) -> None:
        labels = np.array([0, 0, 1, 1, 1])
        x = np.arange(5.0)
        y = np.arange(5.0) * 2
        records = list(
            boot.cluster_bootstrap_record_indices((x, y), labels, n_samples=4, seed=2)
        )
        assert len(records) == 4
        assert all(r.ndim == 1 for r in records)


class TestClusterCI:
    def setup_method(self) -> None:
        self.data, self.labels, self.sizes, self.cluster_means = _grouped_fixture()
        self.record_mean = float(self.data.mean())
        self.cluster_equal_mean = float(self.cluster_means.mean())
        self.seed = 20240607

    def test_alias_function_is_same(self) -> None:
        assert boot.cluster_bootstrap_ci is boot.cluster_ci

    def test_replay_same_seed(self) -> None:
        a, dist_a = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=300,
            seed=self.seed,
            return_dist=True,
        )
        b, dist_b = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=300,
            seed=self.seed,
            return_dist=True,
        )
        assert_array_equal(a, b)
        assert_array_equal(dist_a, dist_b)

    def test_replay_generator_and_seedsequence(self) -> None:
        out_gen_1 = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=np.random.default_rng(123),
        )
        out_gen_2 = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=np.random.default_rng(123),
        )
        assert_allclose(out_gen_1, out_gen_2)
        out_ss_1 = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=np.random.SeedSequence(7),
        )
        out_ss_2 = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=np.random.SeedSequence(7),
        )
        assert_allclose(out_ss_1, out_ss_2)

    def test_default_weighting_is_cluster(self) -> None:
        default, dist_default = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=300,
            seed=self.seed,
            return_dist=True,
        )
        explicit, dist_explicit = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=300,
            seed=self.seed,
            weighting="cluster",
            return_dist=True,
        )
        assert_array_equal(default, explicit)
        assert_array_equal(dist_default, dist_explicit)

    @pytest.mark.parametrize(
        "alias",
        [
            "cluster",
            "clusters",
            "group",
            "groups",
            "subject",
            "subjects",
            "equal_cluster",
            "cluster_equal",
            "cluster-equal",
            "cluster_weighted",
            "cluster_weight",
            "by_subject",
            True,
            1,
        ],
    )
    def test_cluster_weighting_aliases(self, alias: Any) -> None:
        expected = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=11,
            weighting="cluster",
        )
        result = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=11,
            weighting=alias,
        )
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "alias",
        [
            "record",
            "records",
            "observation",
            "observations",
            "row",
            "rows",
            "equal_record",
            "record-equal",
            "record_weight",
            "by_record",
            False,
            0,
        ],
    )
    def test_record_weighting_aliases(self, alias: Any) -> None:
        expected = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=11,
            weighting="record",
        )
        result = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            n_samples=200,
            seed=11,
            weighting=alias,
        )
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"groups": "labels"},
            {"group": "labels"},
            {"cluster_ids": "labels"},
            {"cluster_id": "labels"},
            {"subjects": "labels"},
            {"cluster": "labels"},
        ],
    )
    def test_label_keyword_aliases_via_cluster_ci(self, kwargs: dict) -> None:
        target = {key: self.labels for key in kwargs}
        result = boot.cluster_ci(
            self.data, method="pi", n_samples=100, seed=4, **target
        )
        expected = boot.cluster_ci(
            self.data, self.labels, method="pi", n_samples=100, seed=4
        )
        assert_allclose(result, expected)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"clusters": "labels"},
            {"groups": "labels"},
            {"group": "labels"},
            {"cluster_ids": "labels"},
            {"subjects": "labels"},
            {"cluster": "labels"},
        ],
    )
    def test_ci_routes_to_cluster_engine(self, kwargs: dict) -> None:
        target = {key: self.labels for key in kwargs}
        via_ci = boot.ci(self.data, method="pi", n_samples=100, seed=4, **target)
        via_cluster_ci = boot.cluster_ci(
            self.data, self.labels, method="pi", n_samples=100, seed=4
        )
        assert_allclose(via_ci, via_cluster_ci)

    def test_weighting_semantics_on_replicate(self) -> None:
        structure = _prepare_clusters(self.labels, len(self.data))
        draws = np.array([0, 0, 2, 5, 5, 1])
        cluster_value = _cluster_replicate_stat(
            np.average, (self.data,), structure, draws, "cluster"
        )
        expected_cluster = float(np.mean([self.cluster_means[d] for d in draws]))
        assert_allclose(cluster_value, expected_cluster, rtol=1e-12)

        record_value = _cluster_replicate_stat(
            np.average, (self.data,), structure, draws, "record"
        )
        pooled = np.concatenate([self.data[self.labels == int(d)] for d in draws])
        assert_allclose(record_value, pooled.mean(), rtol=1e-12)

    def test_observed_center_and_weights(self) -> None:
        calls: list = []

        def capturing_mean(x: Any, weights: Any = None) -> float:
            x_arr = np.asarray(x)
            if weights is None:
                calls.append(("record", x_arr.copy(), None))
                return float(x_arr.mean())
            w = np.asarray(weights, dtype=float)
            calls.append(("cluster", x_arr.copy(), w.copy()))
            return float(np.average(x_arr, weights=w))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InstabilityWarning)
            boot.cluster_ci(
                self.data,
                self.labels,
                statfunction=capturing_mean,
                method="pi",
                n_samples=5,
                seed=1,
                weighting="cluster",
            )

        kind, observed_x, observed_w = calls[-1]
        assert kind == "cluster"
        assert_array_equal(observed_x, self.data)
        assert observed_w.shape == self.data.shape
        # Each cluster carries total weight 1/K: cluster-equal estimand.
        for k in range(len(self.sizes)):
            mask = self.labels == k
            assert_allclose(observed_w[mask].sum(), 1.0 / len(self.sizes), rtol=1e-12)
        assert_allclose(
            np.average(self.data, weights=observed_w),
            self.cluster_equal_mean,
            rtol=1e-12,
        )

        # Record mode observes the plain pooled (record-equal) mean.
        calls.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InstabilityWarning)
            boot.cluster_ci(
                self.data,
                self.labels,
                statfunction=capturing_mean,
                method="pi",
                n_samples=5,
                seed=1,
                weighting="record",
            )
        kind, observed_x, observed_w = calls[-1]
        assert kind == "record"
        assert observed_w is None
        assert_allclose(observed_x.mean(), self.record_mean, rtol=1e-12)

    def test_equal_cluster_sizes_weightings_coincide(self) -> None:
        labels = np.repeat(np.arange(4), 3)
        data = np.array([1.0, 1.2, 0.9, 4.0, 4.1, 3.9, 7.0, 7.2, 6.8, 10.0, 10.1, 9.9])
        cluster_dist = boot.cluster_ci(
            data,
            labels,
            method="pi",
            n_samples=400,
            seed=31,
            weighting="cluster",
            return_dist=True,
        )
        record_dist = boot.cluster_ci(
            data,
            labels,
            method="pi",
            n_samples=400,
            seed=31,
            weighting="record",
            return_dist=True,
        )
        # Uniform cluster weights reduce to the pooled mean; the two paths
        # only differ by floating-point summation order (~1e-15).
        assert_allclose(cluster_dist[1], record_dist[1], rtol=1e-14, atol=1e-14)
        assert_allclose(cluster_dist[0], record_dist[0], rtol=1e-14, atol=1e-14)

    def test_cluster_interval_wider_than_row_under_correlation(self) -> None:
        # Strong intra-cluster correlation / between-cluster separation:
        # record-wise resampling treats visits as independent and is too narrow.
        cluster_out = boot.cluster_ci(
            self.data, self.labels, method="pi", n_samples=3000, seed=11
        )
        row_out = boot.ci(self.data, method="pi", n_samples=3000, seed=11)
        cluster_width = cluster_out[1] - cluster_out[0]
        row_width = row_out[1] - row_out[0]
        assert cluster_width > row_width * 1.5

    def test_bca_cluster_replay_and_shape(self) -> None:
        out1 = boot.cluster_ci(
            self.data, self.labels, method="bca", n_samples=1000, seed=10
        )
        out2 = boot.cluster_ci(
            self.data, self.labels, method="bca", n_samples=1000, seed=10
        )
        assert_allclose(out1, out2)
        assert out1.shape == (2,)
        assert np.all(np.isfinite(out1))

        multi = boot.cluster_ci(
            self.data,
            self.labels,
            method="bca",
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=1000,
            seed=12,
        )
        assert multi.shape == (4,)
        assert np.all(np.isfinite(multi))
        assert np.all(np.diff(multi) > 0)

    def test_bca_cluster_jackknife_is_cluster_level(self) -> None:
        labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
        data = np.array([1.0, 1.1, 2.0, 2.1, 1.9, 3.0, 3.1, 2.9, 4.0, 4.2])
        structure = _prepare_clusters(labels, len(data))
        cluster_means = np.array([data[labels == k].mean() for k in range(4)])

        j_record = _cluster_jackknife_stats(np.average, (data,), structure, "record")
        expected_record = np.array([data[labels != k].mean() for k in range(4)])
        assert_allclose(j_record, expected_record, rtol=1e-12)

        j_cluster = _cluster_jackknife_stats(np.average, (data,), structure, "cluster")
        expected_cluster = np.array(
            [np.mean([cluster_means[c] for c in range(4) if c != k]) for k in range(4)]
        )
        assert_allclose(j_cluster, expected_cluster, rtol=1e-12)

    def test_bca_with_multivariate_stat(self) -> None:
        labels = np.repeat(np.arange(4), 3)
        x = np.tile(np.arange(3, dtype=float), 4)
        y = (
            np.repeat([0.0, 10.0, 20.0, 30.0], 3)
            + 2.0 * x
            + np.array([0.1, -0.1, 0.0] * 4)
        )

        # A plain record-level statistic works with record-equal weighting;
        # whole clusters keep the (x, y) pairing and within-cluster structure.
        slope = boot.cluster_ci(
            (x, y),
            labels,
            lambda a, b: np.polyfit(a, b, 1)[0],
            method="bca",
            alpha=(0.1, 0.9),
            n_samples=500,
            seed=3,
            weighting="record",
        )
        assert slope.shape == (2,)
        assert np.all(np.isfinite(slope))

        coeffs = boot.cluster_ci(
            (x, y),
            labels,
            lambda a, b: np.polyfit(a, b, 1),
            method="pi",
            alpha=(0.1, 0.9),
            n_samples=500,
            seed=3,
            weighting="record",
        )
        assert coeffs.shape == (2, 2)
        assert np.all(np.isfinite(coeffs))

        # Cluster-equal weighting with a weights-aware wrapper: np.polyfit
        # takes its weights through ``w`` rather than ``weights``.
        def weighted_slope(a: Any, b: Any, weights: Any = None) -> float:
            if weights is None:
                return float(np.polyfit(a, b, 1)[0])
            return float(np.polyfit(a, b, 1, w=weights)[0])

        wslope = boot.cluster_ci(
            (x, y),
            labels,
            weighted_slope,
            method="bca",
            alpha=(0.1, 0.9),
            n_samples=300,
            seed=4,
            weighting="cluster",
        )
        assert wslope.shape == (2,)
        assert np.all(np.isfinite(wslope))

    def test_extra_keyword_aliases(self) -> None:
        labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
        data = np.array([1.0, 1.1, 2.0, 2.1, 1.9, 3.0, 3.1, 2.9, 4.0, 4.2])
        via_weight_kw = boot.cluster_ci(
            data, labels, method="pi", n_samples=100, seed=6, weight="record"
        )
        via_weighting = boot.cluster_ci(
            data, labels, method="pi", n_samples=100, seed=6, weighting="record"
        )
        assert_allclose(via_weight_kw, via_weighting)

        # ci-only knobs accepted and ignored where irrelevant.
        out = boot.cluster_ci(
            data,
            labels,
            method="pi",
            n_samples=50,
            seed=6,
            multi="paired",
            epsilon=0.01,
        )
        assert out.shape == (2,)

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            boot.cluster_ci(data, labels, n_samples=5, definitely_not_a_param=1)

    def test_errorbar_output_matches_endpoints(self) -> None:
        labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
        data = np.array([1.0, 1.1, 2.0, 2.1, 1.9, 3.0, 3.1, 2.9, 4.0, 4.2])
        cluster_means = np.array([data[labels == k].mean() for k in range(4)])
        center = cluster_means.mean()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InstabilityWarning)
            err = boot.cluster_ci(
                data,
                labels,
                method="pi",
                n_samples=200,
                seed=5,
                output="errorbar",
                weighting="cluster",
            )
            lowhigh = boot.cluster_ci(
                data,
                labels,
                method="pi",
                n_samples=200,
                seed=5,
                output="lowhigh",
                weighting="cluster",
            )
        assert err.shape == (2, 1)
        assert_allclose(err.T, np.abs(center - lowhigh)[np.newaxis], rtol=1e-12)

    def test_pinned_percentile_values(self) -> None:
        labels = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3])
        data = np.array([1.0, 1.1, 2.0, 2.1, 1.9, 3.0, 3.1, 2.9, 4.0, 4.2])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InstabilityWarning)
            cluster_out = boot.cluster_ci(
                data,
                labels,
                method="pi",
                n_samples=100,
                seed=42,
                weighting="cluster",
            )
            record_out = boot.cluster_ci(
                data,
                labels,
                method="pi",
                n_samples=100,
                seed=42,
                weighting="record",
            )
        assert_allclose(cluster_out, [1.525, 3.575], rtol=1e-12)
        assert_allclose(record_out, [1.62, 3.44], rtol=1e-12)

    def test_return_dist_is_sorted_and_indexed(self) -> None:
        out, dist = boot.cluster_ci(
            self.data,
            self.labels,
            method="pi",
            alpha=[0.1, 0.9],
            n_samples=100,
            seed=1,
            return_dist=True,
        )
        assert dist.shape == (100,)
        assert np.all(np.diff(dist) >= 0)
        nvals = np.round(99 * np.array([0.1, 0.9])).astype(int)
        assert out[0] == dist[nvals[0]]
        assert out[1] == dist[nvals[1]]

    def test_allequal_data_warns_like_row_bootstrap(self) -> None:
        with pytest.warns(InstabilityWarning, match="(NaN|all equal|undefined)"):
            boot.cluster_ci(
                np.ones(12),
                np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]),
                method="bca",
                n_samples=50,
                seed=1,
            )

    def test_invalid_weighting(self) -> None:
        with pytest.raises(ValueError, match="Invalid cluster weighting"):
            boot.cluster_ci(self.data, self.labels, weighting="both-please")  # type: ignore[arg-type]

    def test_missing_labels(self) -> None:
        with pytest.raises(TypeError, match="cluster_ci"):
            boot.cluster_ci(self.data)

    def test_length_mismatch_ci(self) -> None:
        with pytest.raises(ValueError, match="Cluster labels have"):
            boot.cluster_ci(self.data, self.labels[:-2], n_samples=10)

    def test_labels_2d_ci(self) -> None:
        with pytest.raises(ValueError, match="one-dimensional"):
            boot.cluster_ci(self.data, self.labels.reshape(-1, 1), n_samples=10)

    def test_abc_unsupported_for_clusters(self) -> None:
        with pytest.raises(NotImplementedError, match="ABC"):
            boot.cluster_ci(self.data, self.labels, method="abc")

    def test_invalid_method(self) -> None:
        with pytest.raises(ValueError, match="Method invalid is not supported"):
            boot.cluster_ci(self.data, self.labels, method="invalid")  # type: ignore[arg-type]

    def test_invalid_output(self) -> None:
        with pytest.raises(ValueError, match="Output option invalid is not supported"):
            boot.cluster_ci(self.data, self.labels, output="invalid")  # type: ignore[arg-type]

    def test_numba_unsupported(self) -> None:
        with pytest.raises(NotImplementedError, match="Numba"):
            boot.cluster_ci(self.data, self.labels, use_numba=True)

    def test_bca_requires_two_clusters(self) -> None:
        with pytest.raises(ValueError, match="at least 2 clusters"):
            boot.cluster_ci(
                np.ones(4), np.array([0, 0, 0, 0]), method="bca", n_samples=10
            )

    def test_cluster_weighting_requires_weights_capable_stat(self) -> None:
        with pytest.raises(TypeError, match="weights"):
            boot.cluster_ci(
                self.data,
                self.labels,
                statfunction=lambda x: np.mean(x),
                weighting="cluster",
                n_samples=10,
                seed=1,
            )

    def test_ci_cluster_independent_conflict(self) -> None:
        x = np.arange(12, dtype=float)
        y = np.arange(12, dtype=float)
        labels = np.repeat(np.arange(4), 3)
        with pytest.raises(ValueError, match="independent"):
            boot.ci(
                (x, y),
                lambda a, b: np.average(a) - np.average(b),
                clusters=labels,
                multi="independent",
            )

    def test_record_mode_accepts_plain_stat(self) -> None:
        # A stat without a weights parameter must work in record mode.
        out = boot.cluster_ci(
            self.data,
            self.labels,
            statfunction=lambda x: np.std(x),
            method="pi",
            n_samples=200,
            seed=2,
            weighting="record",
        )
        assert out.shape == (2,)
        assert np.all(np.isfinite(out))
        assert out[0] <= out[1]

    def test_np_mean_uses_weighted_average_adapter(self) -> None:
        arr = np.array([1.0, 2.0, 3.0, 4.0])
        weights = np.array([0.1, 0.2, 0.3, 0.4])
        assert_allclose(
            _call_stat_with_weights(np.mean, (arr,), weights),
            np.average(arr, weights=weights),
        )
        # End-to-end: np.mean with cluster weighting matches np.average.
        via_average = boot.cluster_ci(
            self.data,
            self.labels,
            statfunction=np.average,
            method="pi",
            n_samples=200,
            seed=8,
            weighting="cluster",
            return_dist=True,
        )
        via_mean = boot.cluster_ci(
            self.data,
            self.labels,
            statfunction=np.mean,
            method="pi",
            n_samples=200,
            seed=8,
            weighting="cluster",
            return_dist=True,
        )
        assert_allclose(via_mean[1], via_average[1], rtol=1e-14, atol=1e-14)
        assert_allclose(via_mean[0], via_average[0], rtol=1e-14, atol=1e-14)

    def test_unrelated_typeerror_propagates(self) -> None:
        def bad_stat(x: Any, weights: Any = None) -> float:
            raise TypeError("a different failure inside the statistic")

        with pytest.raises(TypeError, match="a different failure"):
            boot.cluster_ci(
                self.data,
                self.labels,
                statfunction=bad_stat,
                weighting="cluster",
                n_samples=5,
                seed=1,
            )

    def test_empty_clusters_raise(self) -> None:
        with pytest.raises(ValueError, match="At least one cluster"):
            boot.cluster_ci(
                np.array([], dtype=float),
                np.array([], dtype=int),
                n_samples=5,
            )

    def test_ci_delegation_rejects_numba(self) -> None:
        with pytest.raises(NotImplementedError, match="Numba"):
            boot.ci(
                self.data,
                clusters=self.labels,
                n_samples=10,
                use_numba=True,
            )

    def test_multiple_weighting_selectors_rejected(self) -> None:
        with pytest.raises(TypeError, match="Only one cluster-weighting"):
            boot.cluster_ci(
                self.data,
                self.labels,
                n_samples=5,
                weight="record",
                weights="cluster",
            )

    def test_cluster_ci_multi_independent_rejected(self) -> None:
        with pytest.raises(ValueError, match="independent"):
            boot.cluster_ci(
                self.data,
                self.labels,
                n_samples=5,
                multi="independent",
            )

    def test_tuple_data_differing_lengths_rejected(self) -> None:
        with pytest.raises(ValueError, match="differing lengths"):
            boot.cluster_ci(
                (np.arange(5.0), np.arange(6.0)),
                np.array([0, 0, 1, 1, 1]),
                n_samples=5,
            )

    def test_non_callable_statfunction(self) -> None:
        with pytest.raises(TypeError, match="not callable"):
            boot.cluster_ci(
                self.data,
                self.labels,
                statfunction=42,  # type: ignore[arg-type]
                n_samples=5,
            )


class TestClusterPval:
    def test_all_positive(self) -> None:
        data = np.array([1.0, 1.1, 2.0, 2.2, 3.0])
        labels = np.array([0, 0, 1, 1, 2])
        result = boot.cluster_pval(data, labels, n_samples=100, seed=1)
        assert result == 1.0

    def test_replay(self) -> None:
        data, labels, _, _ = _grouped_fixture()
        a = boot.cluster_pval(data, labels, n_samples=200, seed=5)
        b = boot.cluster_pval(data, labels, n_samples=200, seed=5)
        assert_array_equal(a, b)

    def test_weighting_modes_run(self) -> None:
        data, labels, _, _ = _grouped_fixture()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InstabilityWarning)
            p_cluster = boot.cluster_pval(
                data, labels, n_samples=200, seed=5, weighting="cluster"
            )
            p_record = boot.cluster_pval(
                data, labels, n_samples=200, seed=5, weighting="record"
            )
        assert 0.0 <= p_cluster <= 1.0
        assert 0.0 <= p_record <= 1.0

    def test_tuple_data(self) -> None:
        x = np.array([1.0, 1.2, 3.0, 3.1, 2.9])
        y = np.array([2.0, 2.2, 6.0, 6.1, 5.9])
        labels = np.array([0, 0, 1, 1, 1])
        result = boot.cluster_pval(
            (x, y),
            labels,
            statfunction=lambda a, b: np.average(a) - np.average(b),
            n_samples=50,
            seed=9,
            weighting="record",
        )
        assert 0.0 <= float(result) <= 1.0
