"""
Interface of auto_grid: shape of the extent computed per element, errors.
"""

import numpy as np
import pytest

from stats_toolbox.convolution import auto_grid
from stats_toolbox.convolution.auto_grid import grid_extent
from stats_toolbox.distribution import (
    Beta,
    Exponential,
    KDEDistribution,
    Normal,
)
from stats_toolbox.distribution.placeholder import PlaceholderDistribution
from stats_toolbox.errors import (
    BroadcastError,
    GridError,
    InvalidArgumentError,
    UnsupportedOperationError,
)


def _point_mass(mean):
    """Distribution known by its moments only, with a variance of 0"""
    dist = PlaceholderDistribution(())
    dist.set_property("mean", mean)
    dist.set_property("var", 0.0)
    return dist


ARGS = {"via": "cf", "n_std": 5.0, "tail_mass": 1e-8}


def test_extent_has_the_shape_of_the_result():
    """The extent is computed per element: lo and hi have the broadcast shape of the inputs."""
    lo, hi = grid_extent(
        [Normal(np.zeros((3, 1)), 1.0), Normal(np.zeros(4), 1.0)], **ARGS
    )
    assert lo.shape == hi.shape == (3, 4)


@pytest.mark.parametrize(
    "dists, kwargs, error",
    [
        ([], {}, InvalidArgumentError),
        ([Normal(0.0, 1.0)], {"via": "fft"}, InvalidArgumentError),
        ([Normal(0.0, 1.0)], {"n_std": 0.0}, InvalidArgumentError),
        ([Normal(0.0, 1.0)], {"tail_mass": 1.0}, InvalidArgumentError),
        ([Normal(np.zeros(2), 1.0), Normal(np.zeros(3), 1.0)], {}, BroadcastError),
        ([PlaceholderDistribution(())], {}, UnsupportedOperationError),
        ([_point_mass(0.0)], {}, GridError),
        ([_point_mass(np.inf)], {}, GridError),
    ],
    ids=[
        "empty",
        "unknown_via",
        "n_std",
        "tail_mass",
        "shapes",
        "no_criterion",
        "zero_width",
        "infinite",
    ],
)
def test_refuses_invalid_arguments(dists, kwargs, error):
    """Invalid arguments, incompatible shapes, inputs with neither icdf nor moments, and an element of zero width
    raise."""
    with pytest.raises(error):
        grid_extent(dists, **{**ARGS, **kwargs})


def test_one_criterion_is_enough():
    """Without icdf, the moments interval is used."""
    kde = KDEDistribution(np.random.default_rng(0).uniform(size=50), 0.1)
    lo, hi = grid_extent([kde], **ARGS)
    assert lo < kde.mean < hi


def test_auto_grid_shape_matches_the_inputs():
    """The grid carries the batch of the inputs when their scales differ."""
    grid = auto_grid(
        [Normal(np.zeros((3, 1)), [[1.0], [2.0], [3.0]]), Normal(np.zeros(4), 1.0)]
    )
    assert grid.batch_shape == (3, 4)


@pytest.mark.parametrize(
    "dists, kwargs, error, match",
    [
        ([Normal(0.0, 1.0)], {"cf_tol": 0.0}, InvalidArgumentError, "cf_tol"),
        ([Normal(0.0, 1.0)], {"max_n": 1}, InvalidArgumentError, "max_n"),
        ([Beta(2.0, 2.0)], {}, UnsupportedOperationError, "via='pdf'"),
        ([Exponential(1.0)], {"max_n": 8}, GridError, "max_n"),
    ],
    ids=["cf_tol", "max_n_invalid", "missing_cf", "too_many_points"],
)
def test_auto_grid_refuses(dists, kwargs, error, match):
    """An invalid tolerance, an input without cf with via="cf", and a grid beyond max_n raise, with a hint."""
    with pytest.raises(error, match=match):
        auto_grid(dists, **kwargs)
