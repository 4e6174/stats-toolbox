"""Accuracy of the values computed by the distributions.

How the points of x are aligned with the elements of the distribution is checked in
test_distribution_broadcasting.py.
"""

import numpy as np
import pytest
from conftest import (
    ALL_METHODS,
    X_KINDS,
    linear_approx,
    make_input,
    normal_params,
    x_shape_of,
)

from stats_toolbox.non_parametric.core import LinearApproxDistribution
from stats_toolbox.parametric.implem import Normal

# LinearApprox

# Interpolation error dx^2 / 8 * max|f"|: about 2e-3 for the pdf with std 0.5 on the shared grid (dx = 0.075)
LINEAR_TOLERANCE = {"pdf": 5e-3, "cdf": 2e-3, "icdf": 2e-3, "cf": 2e-3}


@pytest.mark.parametrize(
    "per_element_grid", [False, True], ids=["shared", "per_element"]
)
@pytest.mark.parametrize("x_kind", X_KINDS)
def test_linear_approx_matches_normal(shape, x_kind, per_element_grid):
    """A LinearApprox discretizing a Normal on a fine grid matches it within the interpolation error."""
    params = normal_params(np.random.default_rng(0), shape)
    normal = Normal(params["mean"], params["std"])
    linear = linear_approx(params, per_element_grid=per_element_grid)
    rng = np.random.default_rng(5)
    x_shape = x_shape_of(x_kind, shape)
    for method in ALL_METHODS:
        x = make_input(method, x_shape, rng)
        np.testing.assert_allclose(
            getattr(linear, method)(x),
            getattr(normal, method)(x),
            rtol=0,
            atol=LINEAR_TOLERANCE[method],
            err_msg=method,
        )


def test_linear_approx_set_method_from_lists():
    """A method set from list grids interpolates linearly between the given points."""
    dist = LinearApproxDistribution((2,))
    dist.set_method("cdf", [0, 1, 2], [[0, 0], [0.5, 0.2], [1, 1]])
    np.testing.assert_allclose(dist.cdf(0.5), [0.25, 0.1])


@pytest.mark.parametrize(
    "per_element_grid", [False, True], ids=["shared", "per_element"]
)
def test_linear_approx_propagates_nan(per_element_grid):
    """A NaN in x gives a NaN at the same position only, for every method and both kinds of grids."""
    params = normal_params(np.random.default_rng(0), (3,))
    linear = linear_approx(params, per_element_grid=per_element_grid)
    x = np.zeros((4, 3))
    x[1, 2] = np.nan
    for method in ALL_METHODS:
        res = getattr(linear, method)(x)
        assert np.isnan(res[1, 2]), method
        assert np.isnan(res).sum() == 1, method


# Parameters


def test_parameters_set_updates_mean_and_values():
    """After Parameters.set, mean and the methods use the new values (no stale cache)."""
    normal = Normal([0.0, 1.0], 1.0)
    normal.params.set("mean", [2.0, 3.0])
    np.testing.assert_array_equal(normal.mean, [2.0, 3.0])
    np.testing.assert_allclose(normal.cdf([2.0, 3.0]), [0.5, 0.5])
