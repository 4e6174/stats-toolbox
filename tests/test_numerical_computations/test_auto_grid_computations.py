"""
Values of the extent chosen by auto_grid, against intervals known in closed form.
"""

import logging

import numpy as np

from stats_toolbox.convolution import auto_grid, convolve
from stats_toolbox.convolution.auto_grid import grid_extent
from stats_toolbox.distribution import Beta, Exponential, Gamma, Normal

ARGS = {"via": "cf", "n_std": 5.0, "tail_mass": 1e-8}


def test_extent_of_normals_is_the_quantile_interval():
    """For normals, the quantile interval, wider than the moments interval, is the sum of the quantiles of the inputs."""
    lo, hi = grid_extent([Normal(1.0, 1.0), Normal(2.0, 2.0)], **ARGS)
    # Sum of the quantiles of each input, at eps = tail_mass / (2k)
    eps = 1e-8 / 4
    np.testing.assert_allclose(
        lo, Normal(1.0, 1.0).icdf(eps) + Normal(2.0, 2.0).icdf(eps)
    )
    np.testing.assert_allclose(
        hi, Normal(1.0, 1.0).icdf(1 - eps) + Normal(2.0, 2.0).icdf(1 - eps)
    )


def test_extent_is_the_union_of_both_intervals():
    """The moments interval extends the quantile interval where it is wider: the lower tail of an Exponential."""
    lo, hi = grid_extent([Exponential(1.0), Exponential(1.0)], **ARGS)
    np.testing.assert_allclose(
        lo, 2.0 - 5.0 * np.sqrt(2.0)
    )  # moments: below 0, the lower quantiles
    eps = 1e-8 / 4
    np.testing.assert_allclose(
        hi, 2 * Exponential(1.0).icdf(1 - eps)
    )  # quantiles: beyond 2 + 5 sqrt(2)


def test_extent_per_element():
    """Each element has its own extent, proportional to its standard deviation."""
    lo, hi = grid_extent([Normal(0.0, [0.01, 100.0])], **ARGS)
    np.testing.assert_allclose(hi / hi[0], [1.0, 1e4])
    np.testing.assert_allclose(lo, -hi)


def test_via_pdf_covers_each_input():
    """With via="pdf", the interval also covers an input far from the sum of the others' lower quantiles."""
    dists = [Normal(0.0, 1.0), Normal(100.0, 1.0)]
    assert grid_extent(dists, **ARGS)[0] > 80.0
    lo, _ = grid_extent(dists, **{**ARGS, "via": "pdf"})
    assert lo < -5.0


# Grid chosen by auto_grid, and sums computed on it. The values are compared at the grid points, where they do not
# depend on the linear interpolation of the result: dx is chosen for the characteristic functions to vanish at the
# Nyquist frequency, not for the interpolation between the nodes to be accurate.


def test_sum_of_normals_on_auto_grid(caplog):
    """On its automatic grid, the sum of normals is the exact normal, and the grid covers it: no warning."""
    dists = [Normal(2.0, 1.0), Normal(-1.0, 0.5)]
    exact = Normal(1.0, np.sqrt(1.25))
    with caplog.at_level(logging.WARNING, logger="stats_toolbox"):
        grid = auto_grid(dists)
        total = convolve(dists, grid)
    assert not caplog.records
    np.testing.assert_allclose(total.pdf(grid.x), exact.pdf(grid.x), atol=1e-6)
    # The cdf is the trapezoidal integral of the pdf at the step dx = 0.44: error measured 3e-3
    np.testing.assert_allclose(total.cdf(grid.x), exact.cdf(grid.x), atol=5e-3)


def test_sum_of_exponentials_on_auto_grid():
    """On its automatic grid, the sum of exponentials is the Gamma(2): the jumps of their densities set the step."""
    dists = [Exponential(1.5), Exponential(1.5)]
    grid = auto_grid(dists)
    total = convolve(dists, grid)
    # The pdf of Gamma(2) has a kink at 0, so its cf decays as 1 / t^2: aliasing error at the nodes around 0,
    # measured 3e-4
    np.testing.assert_allclose(
        total.pdf(grid.x), Gamma(2.0, 1.5).pdf(grid.x), atol=1e-3
    )


def test_sum_with_an_input_without_cf(caplog):
    """A Beta has no cf: via="pdf" chooses the grid from its sampled density, and the sum has the exact mean."""
    dists = [Beta(2.0, 2.0), Normal(0.0, 1.0)]
    with caplog.at_level(logging.WARNING, logger="stats_toolbox"):
        grid = auto_grid(dists, via="pdf")
        total = convolve(dists, grid, via="pdf")
    assert not caplog.records
    x = grid.x
    # Mean of the interpolated pdf, by the trapezoidal rule at the nodes: the sampled Beta is exact up to ~dx^2
    np.testing.assert_allclose(np.sum(x * total.pdf(x)) * grid.dx, 0.5, atol=1e-3)


def test_larger_cf_tol_gives_a_coarser_grid():
    """A larger tolerance on the characteristic functions allows a larger step."""
    dists = [Exponential(1.0)]
    assert auto_grid(dists, cf_tol=1e-2).dx > auto_grid(dists, cf_tol=1e-3).dx
