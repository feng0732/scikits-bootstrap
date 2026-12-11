from typing import Any, Sequence

import scikits.bootstrap as boot
import numpy as np
from numpy.testing import assert_raises, assert_allclose, assert_array_equal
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
        # With the corrected inclusive start range (0 .. n-block_length), the
        # first sample now draws the terminal block start 2 as its second
        # block, producing [1, 2, 3, 2, 3].
        assert_allclose(
            indices, np.array([[1, 2, 3, 2, 3], [0, 1, 2, 0, 1], [1, 2, 3, 1, 2]])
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

    def test_bootstrap_indices_moving_block_all_starts_equal_probability(self) -> None:
        # Regression for the off-by-one that never sampled the final complete
        # block start n - block_length.
        n_obs, block_length = 12, 4
        n_starts = n_obs - block_length + 1
        n_samples = 30000
        n_blocks = int(np.ceil(n_obs / block_length))
        counts = np.zeros(n_starts, dtype=np.int64)
        gen = boot.bootstrap_indices_moving_block(
            np.arange(n_obs),
            n_samples=n_samples,
            block_length=block_length,
            wrap=False,
            seed=self.seed,
        )
        for indices in gen:
            assert indices.shape == (n_obs,)
            for k in range(n_blocks):
                counts[int(indices[k * block_length])] += 1

        # Every complete legal block, including the terminal block starting at
        # n_obs - block_length, must be drawn.
        assert np.all(counts > 0), counts
        expected = n_samples * n_blocks / n_starts
        # Generous band around the multinomial expectation (~10k draws/start);
        # the fixed seed makes this deterministic and the band is far wider
        # than sampling noise.
        assert np.all(np.abs(counts - expected) < 0.15 * expected), counts

    def test_bootstrap_indices_moving_block_structure_and_length(self) -> None:
        for n_obs in range(1, 16):
            for block_length in range(1, n_obs + 1):
                for wrap in (False, True):
                    rows = list(
                        boot.bootstrap_indices_moving_block(
                            np.arange(n_obs),
                            n_samples=25,
                            block_length=block_length,
                            wrap=wrap,
                            seed=self.seed + n_obs * 100 + block_length,
                        )
                    )
                    assert len(rows) == 25
                    n_blocks = int(np.ceil(n_obs / block_length))
                    for indices in rows:
                        assert indices.shape == (n_obs,)
                        assert indices.dtype.kind in "iu"
                        for k in range(n_blocks):
                            start_pos = k * block_length
                            seg_len = min(block_length, n_obs - start_pos)
                            segment = indices[start_pos : start_pos + seg_len]
                            anchor = int(indices[start_pos])
                            if wrap:
                                assert anchor < n_obs
                                expected_segment = (anchor + np.arange(seg_len)) % n_obs
                            else:
                                assert anchor <= n_obs - block_length
                                expected_segment = anchor + np.arange(seg_len)
                                assert int(segment[-1]) < n_obs
                            assert_array_equal(segment, expected_segment)

    def test_bootstrap_indices_moving_block_block_equals_data_length(self) -> None:
        # A single block as long as the whole series is a legal block length
        # and used to raise ValueError("high <= 0").
        rows = list(
            boot.bootstrap_indices_moving_block(
                np.arange(7), n_samples=4, block_length=7, wrap=False, seed=5
            )
        )
        assert len(rows) == 4
        for indices in rows:
            assert_array_equal(indices, np.arange(7))

    def test_bootstrap_indices_moving_block_wrap_longer_than_data(self) -> None:
        n_obs, block_length = 5, 8
        rows = list(
            boot.bootstrap_indices_moving_block(
                np.arange(n_obs),
                n_samples=50,
                block_length=block_length,
                wrap=True,
                seed=3,
            )
        )
        assert len(rows) == 50
        for indices in rows:
            assert indices.shape == (n_obs,)
            anchor = int(indices[0])
            assert_array_equal(indices, (anchor + np.arange(n_obs)) % n_obs)

    @pytest.mark.parametrize("bad_block_length", [0, -1, -10])
    def test_bootstrap_indices_moving_block_invalid_block_length(
        self, bad_block_length: int
    ) -> None:
        with pytest.raises(ValueError, match="block_length"):
            list(
                boot.bootstrap_indices_moving_block(
                    np.arange(10),
                    n_samples=1,
                    block_length=bad_block_length,
                )
            )

    def test_bootstrap_indices_moving_block_block_too_long_nonwrap(self) -> None:
        with pytest.raises(ValueError, match="wrap=True"):
            next(
                boot.bootstrap_indices_moving_block(
                    np.arange(5), n_samples=1, block_length=6, wrap=False
                )
            )

    def test_bootstrap_indices_moving_block_seed_replay(self) -> None:
        data = np.arange(20)
        kwargs = dict(n_samples=5, block_length=3)
        first = list(
            boot.bootstrap_indices_moving_block(data, seed=self.seed, **kwargs)
        )
        second = list(
            boot.bootstrap_indices_moving_block(data, seed=self.seed, **kwargs)
        )
        for a, b in zip(first, second):
            assert_array_equal(a, b)

        # An existing Generator is forwarded unchanged and replays from the
        # same random state.
        rng_a = np.random.default_rng(self.seed)
        rng_b = np.random.default_rng(self.seed)
        via_rng_a = list(
            boot.bootstrap_indices_moving_block(data, seed=rng_a, **kwargs)
        )
        via_rng_b = list(
            boot.bootstrap_indices_moving_block(data, seed=rng_b, **kwargs)
        )
        for a, b in zip(via_rng_a, via_rng_b):
            assert_array_equal(a, b)
        for a, b in zip(first, via_rng_a):
            assert_array_equal(a, b)

    def test_bootstrap_indices_moving_block_results_not_aliased(self) -> None:
        gen = boot.bootstrap_indices_moving_block(
            np.arange(100), n_samples=6, block_length=4, seed=11
        )
        delivered = [next(gen)]
        snapshot = delivered[0].copy()
        delivered.append(next(gen))
        assert not np.shares_memory(delivered[0], delivered[1])
        delivered.extend(list(gen))
        assert len(delivered) == 6
        # Already delivered index results must not be rewritten by later draws.
        assert_array_equal(delivered[0], snapshot)
        for row in delivered[1:]:
            assert not np.shares_memory(delivered[0], row)

    def test_bootstrap_indices_moving_block_memory_bound(self) -> None:
        import tracemalloc

        n_obs = 1_000_000
        data = np.arange(n_obs, dtype=np.int64)
        tracemalloc.start()
        try:
            gen = boot.bootstrap_indices_moving_block(
                data, n_samples=1, block_length=3, wrap=False, seed=0
            )
            indices = next(gen)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert indices.shape == (n_obs,)
        assert peak < 12 * 1024 * 1024, (
            f"one moving-block result peaked at {peak / 1024 / 1024:.2f} MiB, "
            "which exceeds the 12 MiB limit"
        )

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
