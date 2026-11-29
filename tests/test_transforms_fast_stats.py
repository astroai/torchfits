"""Fast robust statistics (plan ML-2): seeded subsampling, exact opt-out,
vectorised mesh background and sync-free zscale.

Accuracy targets documented in docs/api-transforms.md ("Accuracy"): groups
up to ``FAST_STATS_SAMPLES`` elements are exact; larger groups use a fixed
stratified subsample whose quantile rank error is ~sqrt(q (1 - q) / M).
"""

from __future__ import annotations

import math

import pytest
import torch

from torchfits.transforms import (
    AsymmetricSigmaClip,
    BackgroundSubtract,
    GlobalScalarNorm,
    InterquantileScale,
    MeshBackgroundSubtract,
    PercentileClipNormalize,
    RobustNormalize,
    SigmaNormalize,
    ZScaleNormalize,
    estimate_background,
    zscale_limits,
)
from torchfits.transforms import background as bg_mod
from torchfits.transforms import helpers
from torchfits.transforms.helpers import (
    FAST_STATS_SAMPLES,
    _median,
    _quantile,
    _sample_index,
)


def _big(groups: int = 2, side: int = 512, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    x = 100.0 + 10.0 * torch.randn(groups, side, side, generator=gen)
    hot = torch.rand(groups, side, side, generator=gen) < 0.01
    return torch.where(hot, x + 500.0, x)


class TestSampleIndex:
    def test_sorted_distinct_in_range_and_stratified(self) -> None:
        idx = _sample_index(1_000_003, 4096, torch.device("cpu"))
        assert idx.shape == (4096,)
        assert idx.dtype == torch.int64
        assert bool((idx[1:] > idx[:-1]).all())
        assert int(idx[0]) >= 0 and int(idx[-1]) < 1_000_003
        # one index per stratum [floor(j n / m), floor((j + 1) n / m))
        edges = torch.div(torch.arange(4097) * 1_000_003, 4096, rounding_mode="floor")
        assert bool((idx >= edges[:-1]).all()) and bool((idx < edges[1:]).all())

    def test_deterministic_and_cached(self) -> None:
        helpers._SAMPLE_CACHE.clear()
        a = _sample_index(300_000, 1000, torch.device("cpu"))
        helpers._SAMPLE_CACHE.clear()
        b = _sample_index(300_000, 1000, torch.device("cpu"))
        assert torch.equal(a, b)
        assert _sample_index(300_000, 1000, torch.device("cpu")) is b


class TestExactOptOut:
    def test_small_groups_are_exact_by_default(self) -> None:
        x = torch.randn(3, 4, 64, 64)  # 4096 <= FAST_STATS_SAMPLES
        nan = torch.where(torch.rand_like(x) < 0.1, float("nan"), x)
        want = torch.nanquantile(nan.reshape(3, 4, -1), 0.5, dim=-1)
        got = _median(nan, (-2, -1), max_samples=FAST_STATS_SAMPLES)
        assert torch.equal(got.reshape(3, 4), want)

    def test_exact_matches_nanquantile_on_large_groups(self) -> None:
        x = _big()
        flat = x.reshape(2, -1)
        med, std = estimate_background(x, exact=True)
        want = torch.nanquantile(flat, 0.5, dim=-1)
        assert torch.equal(med.reshape(2), want)
        mad = torch.nanquantile((flat - want[:, None]).abs(), 0.5, dim=-1)
        assert torch.equal(std.reshape(2), mad * 1.4826)

    def test_fast_is_within_documented_rank_tolerance(self) -> None:
        x = _big()
        n = x[0].numel()
        assert n > FAST_STATS_SAMPLES
        flat, _ = torch.sort(x.reshape(2, -1), dim=-1)
        for q in (0.01, 0.5, 0.99):
            got = _quantile(x, q, (-2, -1), max_samples=FAST_STATS_SAMPLES)
            # The sampled quantile is the exact quantile of a nearby rank:
            # within 5 standard errors sqrt(q (1-q) / M) of q.
            tol = 5 * math.sqrt(q * (1 - q) / FAST_STATS_SAMPLES)
            for g in range(2):
                rank = torch.searchsorted(flat[g], got.reshape(2)[g]) / n
                assert abs(float(rank) - q) <= tol

    def test_fast_default_is_deterministic(self) -> None:
        x = _big()
        a = estimate_background(x)
        b = estimate_background(x.clone())
        assert all(torch.equal(u, v) for u, v in zip(a, b))

    @pytest.mark.parametrize(
        "make",
        [
            lambda e: RobustNormalize(exact=e),
            lambda e: BackgroundSubtract(exact=e),
            lambda e: SigmaNormalize(exact=e),
            lambda e: ZScaleNormalize(exact=e),
            lambda e: PercentileClipNormalize(exact=e),
            lambda e: GlobalScalarNorm(dim=(-2, -1), exact=e),
            lambda e: InterquantileScale(dim=(-2, -1), exact=e),
            lambda e: AsymmetricSigmaClip(exact=e),
            lambda e: MeshBackgroundSubtract(mesh=(2, 2), exact=e),
        ],
    )
    def test_transforms_take_exact_and_stay_close(self, make) -> None:
        x = _big()
        fast, exact = make(False)(x), make(True)(x)
        assert "exact=True" in repr(make(True))
        assert fast.shape == exact.shape == x.shape
        # Same transform, statistics from a sample: close, not identical. A
        # clip may flip the odd pixel sitting on its threshold.
        scale = exact.abs().amax().clamp_min(1.0)
        close = (fast - exact).abs() <= 0.05 * scale
        assert float(close.float().mean()) > 0.999

    def test_percentile_one_selection_matches_two(self) -> None:
        x = torch.randn(5, 30, 40)
        both = _quantile(x, (0.02, 0.98), (-2, -1))
        assert torch.equal(both[0], _quantile(x, 0.02, (-2, -1)))
        assert torch.equal(both[1], _quantile(x, 0.98, (-2, -1)))


def _sparse_outside_sample(groups: int = 2, side: int = 600) -> torch.Tensor:
    """Frames whose 2000 valid pixels all miss the fixed sample positions
    (group 0), next to one fully valid frame (group 1)."""
    n = side * side
    idx = _sample_index(n, FAST_STATS_SAMPLES, torch.device("cpu"))
    outside = torch.ones(n, dtype=torch.bool)
    outside[idx] = False
    cand = outside.nonzero().flatten()
    pick = cand[torch.linspace(0, len(cand) - 1, 2000).long()]
    gen = torch.Generator().manual_seed(3)
    x = 10.0 + 3.0 * torch.randn(groups, n, generator=gen)
    x[0] = float("nan")
    x[0, pick] = 10.0 + 3.0 * torch.randn(2000, generator=gen)
    return x.reshape(groups, 1, side, side)


class TestSparseValidFallback:
    """A large group whose fixed sample holds too few valid pixels is
    summarised from its own valid pixels (exact when they fit the sample)
    instead of returning NaN."""

    @pytest.mark.parametrize(
        "make",
        [
            RobustNormalize,
            BackgroundSubtract,
            PercentileClipNormalize,
            ZScaleNormalize,
            SigmaNormalize,
            lambda **kw: InterquantileScale(dim=(-3, -2, -1), **kw),
        ],
    )
    def test_transforms_match_exact(self, make) -> None:
        x = _sparse_outside_sample()
        fast, exact = make()(x), make(exact=True)(x)
        assert int(torch.isfinite(fast[0]).sum()) == 2000
        assert torch.allclose(fast[0], exact[0], equal_nan=True, rtol=1e-5, atol=1e-5)

    def test_estimate_background_is_exact_for_the_sparse_group(self) -> None:
        x = _sparse_outside_sample()
        (med, std), (emed, estd) = (
            estimate_background(x),
            estimate_background(x, exact=True),
        )
        assert torch.isfinite(med).all() and torch.isfinite(std).all()
        assert torch.equal(med[0], emed[0]) and torch.equal(std[0], estd[0])
        # The fully valid frame keeps its fixed-position sample.
        assert torch.equal(
            med[1].reshape(()),
            _median(x[1:], (-3, -2, -1), max_samples=FAST_STATS_SAMPLES).reshape(()),
        )

    def test_random_sparse_frame_is_exact(self) -> None:
        # ~0.55 % valid: about 730 of them land in the sample (< 1,024).
        gen = torch.Generator().manual_seed(5)
        x = torch.randn(1, 600, 600, generator=gen)
        keep = torch.rand(x.shape, generator=gen) < 2000 / 360000
        x = torch.where(keep, x, float("nan"))
        got = _quantile(x, (0.1, 0.5, 0.9), (-2, -1), max_samples=FAST_STATS_SAMPLES)
        want = _quantile(x, (0.1, 0.5, 0.9), (-2, -1))
        assert torch.equal(got, want)

    def test_mask_counts_as_invalid(self) -> None:
        x = _sparse_outside_sample()
        finite = torch.isfinite(x)
        y = torch.where(finite, x, 0.0)  # all finite, invalid ones masked
        got = _median(y, (-3, -2, -1), mask=finite, max_samples=FAST_STATS_SAMPLES)
        want = _median(y, (-3, -2, -1), mask=finite)
        assert torch.equal(got[0], want[0])

    def test_valid_sample_of_a_large_valid_set_is_stratified(self) -> None:
        m = 1000
        x = torch.full((2, 200_000), float("nan"))
        x[0, 50_000:60_000] = torch.arange(10_000, dtype=torch.float32)
        x[1, ::7] = 1.0
        out = helpers._valid_sample(x, None, m)
        assert out.shape == (2, m) and bool(torch.isfinite(out).all())
        # group 0: one value from each run of 10 consecutive valid values
        runs = torch.div(out[0], 10, rounding_mode="floor")
        assert torch.equal(runs, torch.arange(m, dtype=torch.float32))
        few = helpers._valid_sample(x[:, :700], None, m)  # 100 valid in group 1
        assert int(torch.isfinite(few[1]).sum()) == 100

    def test_no_host_sync_and_same_values(self) -> None:
        from host_sync_guard import no_host_sync

        x = _sparse_outside_sample()
        cpu = _quantile(x, (0.25, 0.5), (-3, -2, -1), max_samples=FAST_STATS_SAMPLES)
        with no_host_sync():
            accel = _quantile(
                x, (0.25, 0.5), (-3, -2, -1), max_samples=FAST_STATS_SAMPLES
            )
            RobustNormalize()(x)
            estimate_background(x)
        assert torch.equal(cpu, accel)


class TestZScaleIrafCompaction:
    def test_matches_full_sort_reference(self) -> None:
        # The searchsorted compaction picks exactly the pixels a stride over
        # the compacted valid pixels picks (what astropy does).
        gen = torch.Generator().manual_seed(4)
        x = torch.randn(3, 97, 131, generator=gen)
        x[1, ::3, ::5] = float("nan")
        x[2] = float("nan")
        x[2, 5, 7] = 1.0
        z1, z2 = zscale_limits(x, algorithm="iraf")
        for g in range(3):
            row = x[g].reshape(-1)
            want = zscale_limits(row[torch.isfinite(row)], algorithm="iraf", dim=(-1,))
            assert float(z1[g]) == pytest.approx(float(want[0]), rel=1e-6)
            assert float(z2[g]) == pytest.approx(float(want[1]), rel=1e-6)


def _naive_mesh_grid(t: MeshBackgroundSubtract, img: torch.Tensor) -> torch.Tensor:
    """Per-tile Python loop reference (the pre-1.4 algorithm, unfiltered)."""
    height, width = img.shape[-2:]
    gh, gw = min(t.mesh[0], height), min(t.mesh[1], width)
    ys = torch.linspace(0, height, gh + 1).round().long().tolist()
    xs = torch.linspace(0, width, gw + 1).round().long().tolist()
    grid = torch.full((*img.shape[:-2], gh, gw), float("nan"))
    for i in range(gh):
        for j in range(gw):
            tile = img[..., ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
            keep = torch.isfinite(tile)
            med, std = estimate_background(tile, mask=keep, exact=True)
            for _ in range(t.max_iter):
                limit = std * t.n_sigma
                ok = torch.isfinite(limit) & (limit > 0)
                new = keep & (((tile - med).abs() <= limit) | ~ok)
                if torch.equal(new, keep):
                    break
                keep = new
                med, std = estimate_background(tile, mask=keep, exact=True)
            grid[..., i, j] = med[..., 0, 0]
    return grid


class TestVectorisedMesh:
    @pytest.mark.parametrize("shape", [(2, 37, 53), (1, 64, 64), (3, 2, 30, 41)])
    @pytest.mark.parametrize("mesh", [(1, 1), (3, 5), (8, 8)])
    def test_exact_grid_matches_per_tile_loop(self, shape, mesh) -> None:
        gen = torch.Generator().manual_seed(7)
        img = 10.0 + torch.randn(*shape, generator=gen)
        img = torch.where(torch.rand(*shape, generator=gen) < 0.05, img + 40.0, img)
        img.view(-1)[::23] = float("nan")
        t = MeshBackgroundSubtract(
            mesh=mesh, filter_mesh=False, min_tile_pixels=1, exact=True
        )
        got = t._estimate_grid(img, None, None)
        want = _naive_mesh_grid(t, img)
        assert torch.equal(got, want)

    def test_sorted_window_clip_matches_selection_loop(self) -> None:
        gen = torch.Generator().manual_seed(11)
        for trial in range(60):
            rows, n = 1 + trial % 7, 1 + (trial * 37) % 211
            x = torch.randint(0, 6, (rows, n), generator=gen).float()
            if trial % 2:
                x = x + torch.randn(rows, n, generator=gen)
            keep = torch.rand(rows, n, generator=gen) > 0.3
            fast = bg_mod._sorted_clipped_median(x, keep, n_sigma=1.5, max_iter=4)
            ref = bg_mod._selection_clipped_center(
                x, keep, None, weighted=False, n_sigma=1.5, max_iter=4
            )
            assert torch.equal(torch.nan_to_num(fast, 9e9), torch.nan_to_num(ref, 9e9))

    def test_sampled_tiles_close_to_exact(self) -> None:
        img = _big(groups=1, side=512)  # 64 x 64 = 4096-px tiles at mesh 8
        fast = MeshBackgroundSubtract(mesh=(4, 4))
        exact = MeshBackgroundSubtract(mesh=(4, 4), exact=True)
        fast(img), exact(img)
        # 16384-px tiles read through a 4096-pixel sample: ~0.02 sigma.
        assert float((fast._last_bg - exact._last_bg).abs().amax()) < 0.1 * 10.0
