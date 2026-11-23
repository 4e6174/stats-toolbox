"""
Accuracy of the values computed by linear approximation.
"""

import numpy as np
import pytest
from conftest import ALL_METHODS, linear_approx, make_input, normal_params

from stats_toolbox.distribution import LinearApproxDistribution, Normal

# Interpolation error dx^2 / 8 * max|f"|: about 2e-3 for the pdf with std 0.5 on the shared grid (dx = 0.075)
LINEAR_TOLERANCE = {"pdf": 5e-3, "cdf": 2e-3, "icdf": 2e-3, "cf": 2e-3}


@pytest.mark.parametrize(
    "per_element_grid", [False, True], ids=["shared", "per_element"]
)
def test_linear_approx_matches_normal(per_element_grid):
    """A LinearApprox discretizing a Normal on a fine grid matches it within the interpolation error."""
    shape = (3, 4)
    params = normal_params(np.random.default_rng(0), shape)
    normal = Normal(params["mean"], params["std"])
    linear = linear_approx(params, per_element_grid=per_element_grid)
    rng = np.random.default_rng(5)
    for method in ALL_METHODS:
        x = make_input(method, (50, *shape), rng)
        np.testing.assert_allclose(
            getattr(linear, method)(x),
            getattr(normal, method)(x),
            rtol=0,
            atol=LINEAR_TOLERANCE[method],
            err_msg=method,
        )


# Grid of 2 points of each method, and values inside and outside it: pdf and cf are 0 outside their grid, cdf is
# extrapolated then clipped to [0, 1], icdf is extrapolated
OUTSIDE_THE_GRID = {
    "pdf": ([0.0, 1.0], [1.0, 1.0], [-1.0, 0.5, 2.0], [0.0, 1.0, 0.0]),
    "cdf": ([0.0, 1.0], [0.2, 0.8], [-1.0, 0.5, 2.0], [0.0, 0.5, 1.0]),
    "icdf": ([0.25, 0.75], [1.0, 3.0], [0.0, 0.5, 1.0], [0.0, 2.0, 4.0]),
    "cf": ([-1.0, 1.0], [0.5, 0.5], [-2.0, 0.0, 2.0], [0.0, 0.5, 0.0]),
}


@pytest.mark.parametrize("method", ALL_METHODS)
def test_linear_approx_outside_the_grid(method):
    """Each method has its own behavior outside its grid: 0 for pdf and cf, extrapolation clipped to [0, 1] for cdf,
    extrapolation for icdf."""
    x_grid, y_grid, x, expected = OUTSIDE_THE_GRID[method]
    dist = LinearApproxDistribution(shape=())
    dist.set_method(method, x_grid, y_grid)
    np.testing.assert_allclose(getattr(dist, method)(np.array(x)), expected)
