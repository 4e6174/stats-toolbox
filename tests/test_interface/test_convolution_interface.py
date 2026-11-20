"""
Interface of convolve: type and shape of the result, methods and properties provided, per-element grids, errors.

The shapes of the distributions broadcast together, and element [i] of the result is the sum of the elements [i]
of the inputs.
"""

import numpy as np
import pytest

from stats_toolbox.convolution import FourierGrid, convolve
from stats_toolbox.distribution import (
    Beta,
    Exponential,
    LinearApproxDistribution,
    Normal,
    as_grid_points,
)
from stats_toolbox.errors import (
    BroadcastError,
    InvalidArgumentError,
    ShapeError,
    UnsupportedOperationError,
)
from stats_toolbox.transforms import Bounds, TruncatedDistribution

GRID = FourierGrid(-20.0, 0.05, 1024)  # covers [-20, 31.15]
X = np.linspace(-5.0, 10.0, 7)  # (7,)


def _normal(shape):
    """Normal distribution of shape `shape`, with means differing between the elements"""
    means = np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape) / 4
    return Normal(means, 1.0)


def _exponential(shape):
    means = 1.0 + np.arange(int(np.prod(shape)), dtype=np.float64).reshape(shape) / 4
    return Exponential(means)


# Type and shape of the result


@pytest.mark.parametrize("via", ["cf", "pdf"])
@pytest.mark.parametrize(
    "shape_1, shape_2, expected",
    [((), (), ()), ((3,), (), (3,)), ((), (3,), (3,)), ((3, 1), (4,), (3, 4))],
)
def test_shape_is_broadcast(shape_1, shape_2, expected, via):
    """The result is a LinearApproxDistribution, whose shape is the broadcast of the shapes of the inputs."""
    total = convolve([_normal(shape_1), _exponential(shape_2)], GRID, via=via)
    assert isinstance(total, LinearApproxDistribution)
    assert total.shape == expected
    assert total.mean.shape == expected
    assert total.var.shape == expected
    for method in ("pdf", "cdf", "cf"):
        assert getattr(total, method)(as_grid_points(X, total)).shape == (7, *expected)


@pytest.mark.parametrize("via", ["cf", "pdf"])
def test_elements_match_isolated_sums(via):
    """Element [i, j] of a batched sum is the sum of the elements [i, j] of the inputs, computed on its own."""
    normal, exponential = _normal((3, 1)), _exponential((4,))
    total = convolve([normal, exponential], GRID, via=via)
    x = X[:, None, None]
    for i, j in [(0, 0), (1, 2), (2, 3)]:
        isolated = convolve(
            [Normal(normal.mean[i, 0], 1.0), Exponential(exponential.mean[j])],
            GRID,
            via=via,
        )
        for method in ("pdf", "cdf", "cf"):
            np.testing.assert_allclose(
                getattr(total, method)(x)[:, i, j],
                getattr(isolated, method)(X),
                rtol=0,
                atol=1e-12,
            )


def test_single_distribution():
    """A single distribution gives its discretization on the grid."""
    total = convolve([Normal(0.0, 1.0)], GRID)
    assert total.shape == ()
    np.testing.assert_allclose(
        total.pdf(GRID.x), Normal(0.0, 1.0).pdf(GRID.x), atol=1e-12
    )


# Methods and properties provided


def test_icdf_and_sample_are_not_available():
    """The result provides pdf, cdf and cf, but not icdf, nor sample."""
    total = convolve([Normal(0.0, 1.0), Exponential(1.0)], GRID)
    with pytest.raises(UnsupportedOperationError):
        total.icdf(0.5)
    with pytest.raises(UnsupportedOperationError):
        total.sample(10, rng=0)


def test_moments_are_not_set_when_an_input_lacks_them():
    """Without the mean and var of an input, the mean and var of the sum are not available."""
    truncated = TruncatedDistribution(Normal(0.0, 1.0), Bounds(-1.0, 1.0))
    total = convolve([truncated, Normal(0.0, 1.0)], GRID, via="pdf")
    with pytest.raises(UnsupportedOperationError):
        _ = total.mean
    with pytest.raises(UnsupportedOperationError):
        _ = total.var


# Per-element grids


def test_per_element_grid_matches_isolated_sums():
    """Element [i] computed on a batch of grids is the sum computed on its own on grid [i]."""
    x0 = np.array([-20.0, -10.0, 0.0])
    normal = _normal((3,))
    total = convolve([normal, Normal(1.0, 1.0)], FourierGrid(x0, 0.05, 1024))
    for i in range(3):
        isolated = convolve(
            [Normal(normal.mean[i], 1.0), Normal(1.0, 1.0)],
            FourierGrid(x0[i], 0.05, 1024),
        )
        np.testing.assert_allclose(
            total.pdf(X[:, None])[:, i], isolated.pdf(X), rtol=0, atol=1e-12
        )


# Errors


@pytest.mark.parametrize(
    "dists, grid, via, error",
    [
        ([], GRID, "cf", InvalidArgumentError),
        ([Normal(0.0, 1.0)], GRID, "fft", InvalidArgumentError),
        ([_normal((2,)), _exponential((3,))], GRID, "cf", BroadcastError),
        (
            [_normal((3,))],
            FourierGrid(np.array([-20.0, -10.0]), 0.05, 1024),
            "cf",
            ShapeError,
        ),
    ],
    ids=["empty", "unknown_via", "incompatible_shapes", "grid_batch_enlarging_shape"],
)
def test_refuses_invalid_arguments(dists, grid, via, error):
    """No distribution, an unknown via, incompatible shapes, or a grid batch that would enlarge the shape of the
    result raise."""
    with pytest.raises(error):
        convolve(dists, grid, via=via)


def test_missing_cf_suggests_via_pdf():
    """Without the cf of an input, via="cf" raises and suggests via="pdf", which works."""
    with pytest.raises(UnsupportedOperationError, match="via='pdf'"):
        convolve([Beta(2.0, 2.0), Normal(0.0, 1.0)], GRID)
    assert convolve([Beta(2.0, 2.0), Normal(0.0, 1.0)], GRID, via="pdf").shape == ()
