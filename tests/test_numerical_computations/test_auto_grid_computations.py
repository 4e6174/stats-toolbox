"""
Values of the extent chosen by auto_grid, against intervals known in closed form.
"""

import numpy as np

from stats_toolbox.convolution.auto_grid import grid_extent
from stats_toolbox.distribution import Exponential, Normal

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
