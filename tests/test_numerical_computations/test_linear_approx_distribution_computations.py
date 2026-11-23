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


@pytest.mark.parametrize(
    "per_element_grid", [False, True], ids=["shared", "per_element"]
)
def test_linear_approx_matches_normal_on_enlarged_axes(per_element_grid):
    """A LinearApprox of shape (2, 1) evaluated on x (50, 2, 3) matches the Normal broadcast the same way."""
    params = normal_params(np.random.default_rng(0), (2, 1))
    normal = Normal(params["mean"], params["std"])
    linear = linear_approx(params, per_element_grid=per_element_grid)
    rng = np.random.default_rng(6)
    for method in ALL_METHODS:
        x = make_input(method, (50, 2, 3), rng)
        np.testing.assert_allclose(
            getattr(linear, method)(x),
            getattr(normal, method)(x),
            rtol=0,
            atol=LINEAR_TOLERANCE[method],
            err_msg=method,
        )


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


def test_linear_approx_icdf_of_a_cdf_with_a_plateau():
    """The icdf set with left_continuous=True from a cdf flat on [1, 2] is the quantile function inf{x : F(x) >= p}:
    it is 1 at the level of the plateau, then jumps to 2."""
    dist = LinearApproxDistribution(shape=())
    # cdf at x = 0, 1, 2, 3: 0, 0.5, 0.5, 1, so its icdf has the repeated level 0.5
    dist.set_method(
        "icdf", [0.0, 0.5, 0.5, 1.0], [0.0, 1.0, 2.0, 3.0], left_continuous=True
    )
    p = np.array([0.0, 0.25, 0.5, 0.5 + 1e-9, 0.75, 1.0])
    np.testing.assert_allclose(
        dist.icdf(p), [0.0, 0.5, 1.0, 2.0, 2.5, 3.0], rtol=0, atol=1e-8
    )
