"""
Broadcasting rule of the distributions.

The public methods broadcast their argument with the distribution shape following numpy rules, see
docs/broadcasting.md. These tests check the output shapes, the alignment of the points of x with the elements of
the distribution, the shape errors, and the bounds of truncated and censored distributions that enlarge the shape.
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

from stats_toolbox.distribution import (
    LinearApproxDistribution,
    Normal,
    as_grid_points,
)
from stats_toolbox.distribution.transforms import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.errors import BroadcastError

# Output shape


@pytest.mark.parametrize("x_kind", X_KINDS)
def test_shape_matrix(built: Built, x_kind: str):
    """Every method returns np.broadcast_shapes(x.shape, dist.shape), for every kind of x."""
    rng = np.random.default_rng(1)
    x_shape = x_shape_of(x_kind, built.shape)
    out = np.broadcast_shapes(x_shape, built.shape)
    for method in built.case.methods:
        x = make_input(method, x_shape, rng)
        res = getattr(built.dist, method)(x)
        assert np.shape(res) == out, (method, x_shape)


# Alignment of the points of x with the elements of the distribution


@pytest.mark.parametrize("points", ["per_element", "shared"])
def test_elements_match_isolated_distributions(built: Built, points: str):
    """res[i, j] equals element j, built on its own, evaluated at x[i, j], with per-element or shared points."""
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


def test_size_coincidence_is_one_point_per_element():
    """An x of shape dist.shape is read as one point per element, an x of another size raises."""
    dist = Normal([0.0, 1.0, 2.0], 1.0)
    x = np.array([0.5, -1.0, 3.0])
    res = dist.pdf(x)
    assert res.shape == (3,)
    for j in range(3):
        np.testing.assert_allclose(res[j], Normal(float(j), 1.0).pdf(x[j]))
    with pytest.raises(BroadcastError):
        dist.pdf(np.zeros(5))


@pytest.mark.parametrize("per_element_grid", [False, True])
def test_linear_approx_enlarged_axes_of_size_1(per_element_grid: bool):
    """Axes of size 1 of a LinearApprox are enlarged by x: each column equals the evaluation of that column alone."""
    rng = np.random.default_rng(5)
    params = normal_params(rng, (2, 1))
    dist = linear_approx(params, per_element_grid)
    for method in ALL_METHODS:
        x = make_input(method, (5, 2, 3), rng)
        res = getattr(dist, method)(x)
        assert res.shape == (5, 2, 3), method
        for k in range(3):
            expected = getattr(dist, method)(x[..., k : k + 1])[..., 0]
            np.testing.assert_array_equal(res[..., k], expected, err_msg=method)


@pytest.mark.parametrize("x_shape", [(), (5,), (2, 5)])
@pytest.mark.parametrize("dist_shape", [(), (3,), (3, 4)])
def test_as_points_evaluates_each_point_on_every_element(x_shape, dist_shape):
    """as_grid_points adds len(dist.shape) unit axes on the right, without copy: each point of x is evaluated on every
    element, and the output has the shape (*x.shape, *dist.shape)."""
    dist = Normal(np.arange(np.prod(dist_shape, dtype=int)).reshape(dist_shape), 1.0)
    x = np.random.default_rng(0).normal(size=x_shape)
    points = as_grid_points(x, dist)
    assert points.shape == x_shape + (1,) * len(dist_shape)
    assert np.shares_memory(points, x) or x.ndim == 0
    pdf = dist.pdf(points)
    assert np.shape(pdf) == x_shape + dist_shape
    # Element-wise reference: point x[i] on distribution element j
    expected = np.exp(
        -((x[(...,) + (None,) * len(dist_shape)] - dist.mean) ** 2) / 2
    ) / np.sqrt(2 * np.pi)
    np.testing.assert_allclose(pdf, expected)


def test_as_points_accepts_lists():
    """as_grid_points converts lists, like the methods of the distributions."""
    assert as_grid_points([0.0, 1.0], Normal([0.0, 1.0, 2.0], 1.0)).shape == (2, 1)


# Sampling


def test_linear_approx_sample_enlarged_axes_of_size_1():
    """sample_broadcast enlarges the axes of size 1 of a LinearApprox."""
    dist = linear_approx(normal_params(np.random.default_rng(8), (1,)), False)
    assert dist.sample_broadcast(10, (2,), rng=7).shape == (10, 2)


# Incompatible shapes


def test_incompatible_shapes_raise(built: Built):
    """Every method raises a BroadcastError naming both shapes when x does not broadcast."""
    if built.shape == ():
        pytest.skip("any x broadcasts with a distribution of shape ()")
    x = np.zeros(7)
    for method in built.case.methods:
        with pytest.raises(BroadcastError) as info:
            getattr(built.dist, method)(x)
        assert str((7,)) in str(info.value)
        assert str(built.shape) in str(info.value)


# Bounds of truncated and censored distributions


def test_truncated_linear_approx_with_bounds_of_shape_1():
    """Bounds of shape (1,) on a LinearApprox of shape () give a distribution of shape (1,)."""
    x_grid = np.linspace(-6, 6, 101)
    base = LinearApproxDistribution(())
    base.set_method("pdf", x_grid, Normal(0, 1).pdf(x_grid))
    base.set_method("cdf", x_grid, Normal(0, 1).cdf(x_grid))
    trunc = TruncatedDistribution(base, Bounds([-1.0], [1.0]))
    assert trunc.shape == (1,)
    assert trunc.pdf(0.0).shape == (1,)
    assert trunc.cdf(np.zeros((4, 1))).shape == (4, 1)


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_bounds_enlarge_scalar_baseline(cls):
    """Bounds of shape (3,) on a baseline of shape () give a distribution of shape (3,)."""
    dist = cls(Normal(0, 1), Bounds([-1, -2, -3], 5))
    assert dist.shape == (3,)
    assert dist.cdf(0.0).shape == (3,)


def test_bounds_enlarge_batched_baseline():
    """Bounds (2, 3) on a baseline (3,) give a shape (2, 3), element [i, j] using baseline j and bounds [i, j]."""
    means = np.array([0.0, 1.0, 2.0])
    lower = np.array([[-1.0, -2.0, -3.0], [0.0, 0.5, 1.0]])
    dist = TruncatedDistribution(Normal(means, 1.0), Bounds(lower, 4.0))
    assert dist.shape == (2, 3)
    x = np.linspace(0.2, 1.5, 6)[:, None, None]
    res = dist.cdf(x)
    assert res.shape == (6, 2, 3)
    for i in range(2):
        for j in range(3):
            element = TruncatedDistribution(
                Normal(means[j], 1.0), Bounds(lower[i, j], 4.0)
            )
            np.testing.assert_allclose(res[:, i, j], element.cdf(x[:, 0, 0]))


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_enlarged_samples_are_independent(cls):
    """The copies of an enlarged scalar baseline are sampled independently of each other."""
    dist = cls(Normal(0, 1), Bounds([-1.0, -1.0], [1.0, 1.0]))
    samples = dist.sample(20_000, rng=0)
    assert abs(np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]) < 0.05


@pytest.mark.parametrize("cls", [TruncatedDistribution, CensoredDistribution])
def test_incompatible_bounds_raise(cls):
    """Bounds that do not broadcast with the baseline raise a BroadcastError naming both shapes."""
    with pytest.raises(BroadcastError, match=r"\(2,\).*\(3,\)"):
        cls(Normal([0, 1, 2], 1), Bounds([-1, -2], 5))


def test_incompatible_lower_and_upper_raise():
    """Lower and upper bounds that do not broadcast together raise a BroadcastError."""
    with pytest.raises(BroadcastError):
        Bounds([-1, -2], [1, 2, 3])
