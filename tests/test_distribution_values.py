"""Values computed by the distributions: element-wise correctness of the broadcast evaluations.

Output shapes are checked in test_distribution_shapes.py.
References are to specs-broadcasting.md, section 9.
"""

import numpy as np
import pytest
from conftest import (
    ALL_METHODS,
    X_KINDS,
    Built,
    linear_approx,
    make_input,
    normal_params,
    x_shape_of,
)

from stats_toolbox.condition.core import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.non_parametric.core import LinearApproxDistribution
from stats_toolbox.parametric.implem import Exponential, Normal

# 2. res[i, j] is element j evaluated at x[i, j]


@pytest.mark.parametrize("points", ["per_element", "shared"])
def test_values_match_isolated_elements(built: Built, points: str):
    ones = (1,) * len(built.shape)
    x_shape = (5, *built.shape) if points == "per_element" else (5, *ones)
    out = (5, *built.shape)
    rng = np.random.default_rng(2)
    for method in built.case.methods:
        x = np.broadcast_to(make_input(method, x_shape, rng), out)
        res = getattr(built.dist, method)(x)
        for idx in np.ndindex(built.shape):
            column = (slice(None), *idx)
            expected = getattr(built.element(idx), method)(x[column])
            np.testing.assert_allclose(
                res[column], expected, rtol=1e-12, atol=1e-14, err_msg=method
            )


# 3. LinearApprox on a fine grid is consistent with the distribution it discretizes

# Interpolation error dx^2 / 8 * max|f"|: about 2e-3 for the pdf with std 0.5 on the shared grid (dx = 0.075)
LINEAR_TOLERANCE = {"pdf": 5e-3, "cdf": 2e-3, "icdf": 2e-3, "cf": 2e-3}


@pytest.mark.parametrize(
    "per_element_grid", [False, True], ids=["shared", "per_element"]
)
@pytest.mark.parametrize("x_kind", X_KINDS)
def test_linear_approx_matches_normal(shape, x_kind, per_element_grid):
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


# 4. With matching sizes, x is read as one point per element (I2)


def test_size_coincidence_is_one_point_per_element():
    dist = Normal([0.0, 1.0, 2.0], 1.0)
    x = np.array([0.5, -1.0, 3.0])
    res = dist.pdf(x)
    for j in range(3):
        np.testing.assert_allclose(res[j], Normal(float(j), 1.0).pdf(x[j]))


# 8. Bounds


def test_bounds_enlarge_batched_baseline():
    # Element [i, j] uses baseline j and bounds [i, j]
    means = np.array([0.0, 1.0, 2.0])
    lower = np.array([[-1.0, -2.0, -3.0], [0.0, 0.5, 1.0]])
    dist = TruncatedDistribution(Normal(means, 1.0), Bounds(lower, 4.0))
    x = np.linspace(0.2, 1.5, 6)[:, None, None]
    res = dist.cdf(x)
    for i in range(2):
        for j in range(3):
            element = TruncatedDistribution(
                Normal(means[j], 1.0), Bounds(lower[i, j], 4.0)
            )
            np.testing.assert_allclose(res[:, i, j], element.cdf(x[:, 0, 0]))


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_enlarged_samples_are_independent(cls):
    np.random.seed(0)
    dist = cls(Normal(0, 1), Bounds([-1.0, -1.0], [1.0, 1.0]))
    samples = dist.sample(20_000)
    assert abs(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]) < 0.05


# 9. Parameters


def test_parametric_mean_and_var_are_broadcast():
    normal = Normal(0.5, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(normal.mean, [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(normal.var, [1.0, 4.0, 9.0])
    exponential = Exponential([1.0, 2.0])
    np.testing.assert_array_equal(exponential.mean, [1.0, 2.0])
    np.testing.assert_array_equal(exponential.var, [1.0, 4.0])


def test_parameters_set_updates_mean_and_values():
    normal = Normal([0.0, 1.0], 1.0)
    normal.params.set("mean", [2.0, 3.0])
    np.testing.assert_array_equal(normal.mean, [2.0, 3.0])
    np.testing.assert_allclose(normal.cdf([2.0, 3.0]), [0.5, 0.5])


def test_linear_approx_properties_are_broadcast():
    dist = LinearApproxDistribution((3, 4))
    dist.set_property("var", [1, 2, 3, 4])
    np.testing.assert_array_equal(dist.var, np.tile([1.0, 2.0, 3.0, 4.0], (3, 1)))


def test_linear_approx_set_method_from_lists():
    dist = LinearApproxDistribution((2,))
    dist.set_method("cdf", [0, 1, 2], [[0, 0], [0.5, 0.2], [1, 1]])
    np.testing.assert_allclose(dist.cdf(0.5), [0.25, 0.1])


# NaN in x propagates (section 8)


@pytest.mark.parametrize(
    "per_element_grid", [False, True], ids=["shared", "per_element"]
)
def test_linear_approx_propagates_nan(per_element_grid):
    params = normal_params(np.random.default_rng(0), (3,))
    linear = linear_approx(params, per_element_grid=per_element_grid)
    x = np.zeros((4, 3))
    x[1, 2] = np.nan
    for method in ALL_METHODS:
        res = getattr(linear, method)(x)
        assert np.isnan(res[1, 2]), method
        assert np.isnan(res).sum() == 1, method
