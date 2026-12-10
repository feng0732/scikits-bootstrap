from typing import Any, Sequence

import scikits.bootstrap as boot
import numpy as np
from numpy.testing import assert_raises, assert_allclose
import pytest

from scikits.bootstrap.bootstrap import InstabilityWarning

try:
    import pandas as pd

    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class TestCI:
    def setup_method(self) -> None:
        self.data = np.array(
            [
                1.34016346,
                1.73759123,
                1.49898834,
                -0.22864333,
                2.031034,
                2.17032495,
                1.59645265,
                -0.76945156,
                0.56605824,
                -0.11927018,
                -0.1465108,
                -0.79890338,
                0.77183278,
                -0.82819136,
                1.32667483,
                1.05986776,
                2.14408873,
                -1.43464512,
                2.28743654,
                0.42864858,
            ]
        )
        self.x = [1, 2, 3, 4, 5, 6]
        self.y = [2, 1, 2, 5, 1, 2]
        self.z = [2, 1, 1, -1, -1, -4, -8]
        self.seed = 1234567890
        if PANDAS_AVAILABLE:
            self.pds = pd.Series(self.data, index=np.arange(50, 70))

    @pytest.mark.skipif(
        not boot.bootstrap.NUMBA_AVAILABLE, reason="Numba not available"
    )
    def test_numba_close(self) -> None:
        dat = np.random.randint(10, size=50)
        no_numba = boot.ci(dat, n_samples=100000)
        with_numba = boot.ci(dat, n_samples=100000, use_numba=True)
        assert_allclose(no_numba, with_numba, rtol=1e-2)

    def test_invalid_method(self) -> None:
        with pytest.raises(ValueError, match=r"Method invalid is not supported"):
            boot.ci(self.data, method="invalid")  # type: ignore

    def test_invalid_output(self) -> None:
        with pytest.raises(ValueError, match=r"Output option invalid is not supported"):
            boot.ci(self.data, output="invalid")  # type: ignore

    @pytest.mark.skipif(boot.bootstrap.NUMBA_AVAILABLE, reason="Numba is available")
    def test_numba_unavailable(self) -> None:
        with pytest.raises(ValueError):
            boot.ci(self.data, n_samples=100000, use_numba=True)

    def test_bootstrap_indices(self) -> None:
        indices = np.array(
            [
                x
                for x in boot.bootstrap_indices(
                    np.array([1, 2, 3, 4, 5]), n_samples=3, seed=self.seed
                )
            ]
        )
        assert_allclose(
            indices, np.array([[2, 3, 0, 0, 2], [2, 3, 3, 0, 3], [0, 0, 2, 4, 2]])
        )

    def test_bootstrap_indices_moving_block(self) -> None:
        indices = np.array(
            [
                x
                for x in boot.bootstrap_indices_moving_block(
                    np.array([1, 2, 3, 4, 5]), n_samples=3, seed=self.seed
                )
            ]
        )
        assert_allclose(
            indices, np.array([[0, 1, 2, 1, 2], [0, 1, 2, 0, 1], [1, 2, 3, 1, 2]])
        )

    def test_bootstrap_indices_moving_block_wrap(self) -> None:
        indices = np.array(
            [
                x
                for x in boot.bootstrap_indices_moving_block(
                    np.array([1, 2, 3, 4]), n_samples=3, seed=self.seed, wrap=True
                )
            ]
        )
        assert_allclose(indices, np.array([[1, 2, 3, 2], [0, 1, 2, 0], [2, 3, 0, 2]]))

    def test_jackknife_indices(self) -> None:
        indices = np.array([x for x in boot.jackknife_indices(np.array([1, 2, 3]))])
        assert_allclose(indices, np.array([[1, 2], [0, 2], [0, 1]]))

    def test_subsample_indices(self) -> None:
        indices = boot.subsample_indices(self.data, 1000, 0.5)
        # Each sample when sorted must contain len(self.data)/2 unique numbers (eg, be entirely unique)
        for x in indices:
            np.testing.assert_(len(np.unique(x)) == len(self.data) / 2)

    def test_subsample_indices_fixed(self) -> None:
        indices = boot.subsample_indices(self.data, 1000, 10)
        for x in indices:
            assert len(np.unique(x)) == 10

    def test_subsample_size_too_large(self) -> None:
        with pytest.raises(ValueError):
            boot.subsample_indices(self.data, 1000, 30)

    def test_subsample_indices_notsame(self) -> None:
        indices = boot.subsample_indices(np.arange(0, 50), 1000, -1)
        # Test to make sure that subsamples are not all the same.
        # In theory, this test could fail even with correct code, but in
        # practice the probability is too low to care, and the test is useful.
        np.testing.assert_(not np.all(indices[0] == indices[1:]))

    def test_subsample_invalid_size(self) -> None:
        with pytest.raises(ValueError, match="size cannot be -5"):
            boot.subsample_indices(self.data, size=-5)

    def test_abc_simple(self) -> None:
        results = boot.ci(self.data, method="abc", seed=self.seed)
        assert_allclose(results, np.array([0.20982275, 1.20374686]))

    def test_abc_multialpha_defaultstat(self) -> None:
        results = boot.ci(
            self.data, alpha=(0.1, 0.2, 0.8, 0.9), method="abc", seed=self.seed
        )
        assert_allclose(
            results, np.array([0.39472915, 0.51161304, 0.93789723, 1.04407254])
        )

    # I can't actually figure out how to make this work right now...
    #    def test_abc_epsilon(self) -> None:
    #        results = boot.ci_abc(self.data,lambda x,y: np.sum(y*np.sin(100*x))/
    # np.sum(y),alpha=(0.1,0.2,0.8,0.9))
    #        assert_allclose(results,np.array([-0.11925356, -0.03973595,
    # 0.24915691,  0.32083297]))
    #        results = boot.ci_abc(self.data,lambda x,y: np.sum(y*np.sin(100*x))/
    # np.sum(y),alpha=(0.1,0.2,0.8,0.9),epsilon=20000.5)
    #        assert_allclose(results,np.array([-0.11925356, -0.03973595,
    # 0.24915691,  0.32083297]))

    def test_pi_multialpha(self) -> None:
        results = boot.ci(
            self.data, method="pi", alpha=(0.1, 0.2, 0.8, 0.9), seed=self.seed
        )
        assert_allclose(
            results, np.array([0.401879, 0.517506, 0.945416, 1.052798]), rtol=1e-6
        )

    def test_dist(self) -> None:
        out, dist = boot.ci(
            self.data, return_dist=True, method="pi", alpha=[0.1, 0.9], n_samples=100
        )
        assert out[0] == dist[10]
        assert out[1] == dist[89]

    def test_bca_simple(self) -> None:
        results = boot.ci(self.data, seed=self.seed)
        results2 = boot.ci(self.data, alpha=(0.025, 1 - 0.025), seed=self.seed)
        assert_allclose(results, results2)

    def test_bca_errorbar_output_simple(self) -> None:
        results_default = boot.ci(self.data, seed=self.seed)
        results_errorbar = boot.ci(self.data, output="errorbar", seed=self.seed)
        assert_allclose(
            results_errorbar.T, abs(np.average(self.data) - results_default)[np.newaxis]
        )

    def test_abc_errorbar_output_simple(self) -> None:
        results_default = boot.ci(self.data, method="abc")
        results_errorbar = boot.ci(self.data, output="errorbar", method="abc")
        assert_allclose(
            results_errorbar.T, abs(np.average(self.data) - results_default)[np.newaxis]
        )

    def test_abc_errorbar_unsupported(self) -> None:
        with pytest.raises(ValueError, match="Output option invalid is not"):
            boot.ci(self.data, output="invalid", method="abc")  # type: ignore

    def test_errorbar_unsupported(self) -> None:
        with pytest.raises(ValueError, match="Output option invalid is not"):
            boot.ci(self.data, output="invalid")  # type: ignore

    def test_bca_multialpha(self) -> None:
        results = boot.ci(self.data, alpha=(0.1, 0.2, 0.8, 0.9), seed=self.seed)
        assert_allclose(
            results, np.array([0.386674, 0.506714, 0.935628, 1.039683]), rtol=1e-6
        )

    def test_bca_multi_multialpha(self) -> None:
        def statfun(a: Sequence[Any], b: Sequence[Any]) -> Any:
            return np.polyfit(a, b, 1)

        results1 = boot.ci(
            (self.x, self.y),
            statfun,
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=1000,
            seed=self.seed,
        )
        results2 = boot.ci(
            np.vstack((self.x, self.y)).T,
            lambda a: np.polyfit(a[:, 0], a[:, 1], 1),
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=1000,
            seed=self.seed,
        )
        results3 = boot.ci(
            (self.x, self.y),
            statfun,
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=1000,
            seed=self.seed,
            output="errorbar",
        )
        assert_allclose(results1, results2)
        assert_allclose(np.abs(statfun(self.x, self.y) - results1), results3.T)

    def test_bca_multi_indep(self) -> None:
        results1 = boot.ci(
            (self.x, self.z),
            lambda a, b: np.average(a) - np.average(b),
            n_samples=1000,
            multi="independent",
            seed=self.seed,
        )
        assert_allclose(results1, np.array([2.547619, 7.97619]))

    def test_allequal_warn(self) -> None:
        with pytest.warns(InstabilityWarning, match="(NaN|all equal)"):
            boot.ci(np.ones(20), seed=self.seed)

    def test_extremal_warn(self) -> None:
        with pytest.warns(InstabilityWarning, match="extremal"):
            boot.ci([1, 2], n_samples=10, seed=self.seed)

    def test_10_warn(self) -> None:
        with pytest.warns(InstabilityWarning, match="top 10"):
            boot.ci(np.arange(1, 20), n_samples=50, seed=self.seed)

    def test_numba_no_indep(self) -> None:
        with pytest.raises(NotImplementedError, match="Numba for independent data"):
            boot.ci((self.x, self.y), multi="independent", use_numba=True)

    def test_abc_no_indep(self) -> None:
        with pytest.raises(NotImplementedError, match="not currently supported"):
            boot.ci((self.x, self.y), multi="independent", method="abc")

    def test_abc_no_weights(self) -> None:
        with pytest.raises(
            TypeError, match="statfunction does not accept correct arguments"
        ):
            boot.ci(self.x, lambda x: np.average(x), method="abc")  # pragma: no cover

    def test_bca_multi_unequal_paired(self) -> None:  # pragma: no cover
        with pytest.raises(ValueError):
            boot.ci(
                (self.x, self.z),
                lambda a, b: np.average(a) - np.average(b),
                n_samples=1000,
                multi="paired",
                seed=self.seed,
            )

    def test_bca_multi_2dout_multialpha(self) -> None:
        results1 = boot.ci(
            (self.x, self.y),
            lambda a, b: np.polyfit(a, b, 1),
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=2000,
            seed=self.seed,
        )
        results2 = boot.ci(
            np.vstack((self.x, self.y)).T,
            lambda a: np.polyfit(a[:, 0], a[:, 1], 1)[0],
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=2000,
            seed=self.seed,
        )
        results3 = boot.ci(
            np.vstack((self.x, self.y)).T,
            lambda a: np.polyfit(a[:, 0], a[:, 1], 1)[1],
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=2000,
            seed=self.seed,
        )
        assert_allclose(results1[:, 0], results2)
        assert_allclose(results1[:, 1], results3)

    def test_multi_fail(self) -> None:  # pragma: no cover
        assert_raises(
            ValueError,
            boot.ci,
            (self.x, self.z),
            lambda a, b: np.average(a) - np.average(b),
            n_samples=1000,
            multi="indepedent",
        )

    def test_non_callable(self) -> None:
        with pytest.raises(TypeError):
            boot.ci(self.data, "average")  # type: ignore

    def test_abc_with_returndist(self) -> None:
        with pytest.raises(ValueError):
            ci, dist = boot.ci(self.data, method="abc", return_dist=True)

    def test_pi_multi_2dout_multialpha(self) -> None:
        results1 = boot.ci(
            (self.x, self.y),
            lambda a, b: np.polyfit(a, b, 1),
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=2000,
            method="pi",
            seed=self.seed,
        )
        results2 = boot.ci(
            np.vstack((self.x, self.y)).T,
            lambda a: np.polyfit(a[:, 0], a[:, 1], 1)[0],
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=2000,
            method="pi",
            seed=self.seed,
        )
        results3 = boot.ci(
            np.vstack((self.x, self.y)).T,
            lambda a: np.polyfit(a[:, 0], a[:, 1], 1)[1],
            alpha=(0.1, 0.2, 0.8, 0.9),
            n_samples=2000,
            method="pi",
            seed=self.seed,
        )
        assert_allclose(results1[:, 0], results2)
        assert_allclose(results1[:, 1], results3)

    def test_bca_n_samples(self) -> None:
        results = boot.ci(
            self.data, alpha=(0.1, 0.2, 0.8, 0.9), n_samples=500, seed=self.seed
        )
        assert_allclose(
            results, np.array([0.37248, 0.507976, 0.92783, 1.039755]), rtol=1e-6
        )

    def test_pi_simple(self) -> None:
        results = boot.ci(self.data, method="pi", seed=self.seed)
        results2 = boot.ci(
            self.data, method="pi", alpha=(0.025, 1 - 0.025), seed=self.seed
        )
        assert_allclose(results, results2)

    @pytest.mark.skipif(not PANDAS_AVAILABLE, reason="pandas not available")
    def test_abc_pandas_series(self) -> None:
        results = boot.ci(self.pds, method="abc", seed=self.seed)
        results2 = boot.ci(self.data, method="abc", seed=self.seed)
        assert_allclose(results, results2)

    @pytest.mark.skipif(not PANDAS_AVAILABLE, reason="pandas not available")
    def test_bca_pandas_series(self) -> None:
        results = boot.ci(self.pds, seed=self.seed)
        results2 = boot.ci(self.data, seed=self.seed)
        assert_allclose(results, results2)

    @pytest.mark.skipif(not PANDAS_AVAILABLE, reason="pandas not available")
    def test_pi_pandas_series(self) -> None:
        results = boot.ci(self.pds, method="pi", seed=self.seed)
        results2 = boot.ci(self.data, method="pi", seed=self.seed)
        assert_allclose(results, results2)

    def test_invalid_multi(self) -> None:
        with pytest.raises(
            ValueError, match=r"Value `wrong` for multi is not recognized."
        ):
            boot.ci(self.data, multi="wrong")  # type: ignore

    def test_pval(self) -> None:
        result = boot.pval(
            self.data,
            compfunction=lambda s: 0.8 <= s <= 1.2,
            n_samples=500,
            seed=self.seed,
        )
        assert_allclose(result, 0.368)

    def test_pval_default(self) -> None:
        result = boot.pval(
            self.z,
            n_samples=500,
            seed=self.seed,
        )
        assert_allclose(result, 0.096)

    def test_pval_implicit_and_explicit_multi(self) -> None:
        result = boot.pval(
            (self.x, self.y),
            lambda x, y: np.array([np.average(x), np.average(y)]),
            lambda s: s <= 3,
            n_samples=500,
            seed=self.seed,
        )
        result2 = boot.pval(
            (self.x, self.y),
            lambda x, y: np.array([np.average(x), np.average(y)]),
            lambda s: s <= 3,
            n_samples=500,
            seed=self.seed,
            multi=True,
        )
        assert_allclose(result, [0.262, 0.936])
        assert_allclose(result, result2)

    def test_pval_joint_relation_constant_per_resample(self) -> None:
        # Regression test for the joint-probability bug: pval used to sort
        # every component column independently (stat.sort(axis=0)), which
        # paired order statistics from different resamples and could negate a
        # relationship that holds inside every single resample.
        rng = np.random.default_rng(20261209)
        x = rng.normal(size=30)
        const = 7.5
        y = const - x  # y[i] + x[i] == const for every data index

        def statfun(a: Any, b: Any) -> Any:
            return np.array([np.mean(a), np.mean(b)])

        def relation(s: Any) -> bool:
            return abs(s[0] + s[1] - const) < 1e-12

        result = boot.pval(
            (x, y),
            statfun,
            relation,
            n_samples=2000,
            seed=self.seed,
            multi=True,
        )
        # Every resampled vector satisfies the relation, so the joint event
        # has probability exactly 1; the column-sorted code returned 0.
        assert result == 1.0

        # An event that no resampled vector can satisfy is exactly 0.
        impossible = boot.pval(
            (x, y),
            statfun,
            lambda s: s[0] + s[1] < const - 100.0,
            n_samples=2000,
            seed=self.seed,
            multi="paired",
        )
        assert impossible == 0.0

    def test_pval_joint_matches_paired_resampling_distribution(self) -> None:
        # For arbitrary jointly-decidable regions, pval must equal the
        # empirical probability over the very same seeded resamples with the
        # per-resample statistic vectors kept intact, to within 1e-12.
        rng_data = np.random.default_rng(42)
        x = rng_data.normal(size=25)
        const = 3.0
        y = const - x

        def statfun(a: Any, b: Any) -> Any:
            return np.array([np.mean(a), np.mean(b)])

        compfunctions = [
            lambda s: s[0] < s[1],
            lambda s: (s[0] > 0) and (s[1] > const / 2),
            lambda s: (-0.4 < s[0] < 0.4) and (const - 0.5 < s[1] < const + 0.5),
            lambda s: abs(s[0] - (const - s[1])) < 0.05,
        ]
        for seed in (1, 555, self.seed):
            n_samples = 3000
            for compfunction in compfunctions:
                result = boot.pval(
                    (x, y),
                    statfun,
                    compfunction,
                    n_samples=n_samples,
                    seed=seed,
                    multi="paired",
                )

                # Independent oracle: replay the identical index stream and
                # evaluate the predicate on each intact joint vector.
                rng = np.random.default_rng(seed=seed)
                indices = list(boot.bootstrap_indices(x, n_samples, seed=rng))
                stats = np.array([statfun(x[i], y[i]) for i in indices])
                expected = np.mean([compfunction(s) for s in stats])

                assert abs(float(result) - float(expected)) <= 1e-12

    def test_pval_joint_single_array_multicomponent(self) -> None:
        # A single array whose statistic returns several components also keeps
        # the components of one resample paired.
        rng = np.random.default_rng(7)
        data = rng.normal(size=40)

        def statfun(a: Any) -> Any:
            return np.array([np.mean(a), np.std(a, ddof=1)])

        def compfunction(s: Any) -> bool:
            return bool((s[0] > 0) and (s[1] > 0.5))

        seed = 100
        n_samples = 5000
        result = boot.pval(data, statfun, compfunction, n_samples=n_samples, seed=seed)

        rng_idx = np.random.default_rng(seed=seed)
        indices = list(boot.bootstrap_indices(data, n_samples, seed=rng_idx))
        stats = np.array([statfun(data[i]) for i in indices])
        expected = np.mean([compfunction(s) for s in stats])
        assert abs(float(result) - float(expected)) <= 1e-12

    def test_pval_joint_does_not_change_univariate_or_paired_marginals(self) -> None:
        # The fix must not alter the sampling meaning/results of univariate
        # pval or of elementwise criteria on paired multi-component input.
        assert boot.pval(
            self.data,
            compfunction=lambda s: 0.8 <= s <= 1.2,
            n_samples=500,
            seed=self.seed,
        ) == pytest.approx(0.368, abs=1e-12)
        assert boot.pval(self.z, n_samples=500, seed=self.seed) == pytest.approx(
            0.096, abs=1e-12
        )
        result = boot.pval(
            (self.x, self.y),
            lambda x, y: np.array([np.average(x), np.average(y)]),
            lambda s: s <= 3,
            n_samples=500,
            seed=self.seed,
        )
        assert_allclose(result, [0.262, 0.936], atol=1e-12)
