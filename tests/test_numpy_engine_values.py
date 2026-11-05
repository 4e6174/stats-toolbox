"""Values computed by the numpy engine: search results, interpolation and NaN propagation.

Accepted and refused shapes are checked in test_numpy_engine_shapes.py.
"""

import numpy as np
import pytest

from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.numpy_engine.utils import (
    count_lower_grid_points,
    multi_dim_index_search,
)

GRID_1D = np.linspace(0.0, 10.0, 11)  # (11,)
GRID_3 = np.stack([GRID_1D, 2 * GRID_1D, GRID_1D + 1], axis=1)  # (11, 3)
OFFSETS = np.array([1.0, 2.0, 3.0])


def _values(shape):
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


def _affine_interpolator(x_grid):
    """y = 2 x + offset on each of the 3 elements: the interpolation is exact"""
    x_points = x_grid.reshape(x_grid.shape + (1,) * (2 - x_grid.ndim))
    y_grid = 2 * np.broadcast_to(x_points, GRID_3.shape) + OFFSETS
    return LinearInterpolator(x_grid, y_grid)


# Search tools


def test_index_search_values():
    """Each value gets the index of its segment in its own column, and values beyond the grid are flagged outside."""
    values = np.array([[2.3, 4.5, 1.5], [1.7, 3.4, 11.5]])
    results = multi_dim_index_search(values, GRID_3)
    np.testing.assert_array_equal(results.indexes, [[2, 2, 0], [1, 1, 9]])
    np.testing.assert_array_equal(
        results.outside_values, [[False, False, False], [False, False, True]]
    )


@pytest.mark.parametrize("n_values", [2, 50])
def test_count_lower_grid_points_both_strategies(n_values):
    """Both counting strategies (direct comparison and merged sort) give the brute-force count."""
    # Few values: direct comparison, many values: merged sort
    values = _values((n_values, 3))
    expected = (GRID_3[None] < values[:, None]).sum(axis=1)
    np.testing.assert_array_equal(count_lower_grid_points(values, GRID_3), expected)


# LinearInterpolator


@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_is_exact_on_affine_functions(x_grid):
    """The interpolation of an affine function is exact, with a shared or a per-element x grid."""
    x = _values((5, 3))
    np.testing.assert_allclose(_affine_interpolator(x_grid)(x), 2 * x + OFFSETS)


@pytest.mark.parametrize("shape", [(), (5,), (5, 3)])
def test_interpolator_on_1d_grids(shape):
    """1D grids interpolate values of any shape exactly."""
    x = _values(shape)
    np.testing.assert_allclose(LinearInterpolator(GRID_1D, 2 * GRID_1D)(x), 2 * x)


@pytest.mark.parametrize("outside", ["extrapolate", "fill", "clip"])
@pytest.mark.parametrize("n_values", [2, 50])
@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_propagates_nan(x_grid, n_values, outside):
    """A NaN in x gives a NaN at the same position only, for every outside mode and both counting strategies."""
    x = _values((n_values, 3))
    x[0, 1] = np.nan
    res = _affine_interpolator(x_grid)(x, outside=outside, fill_value=0.0)
    assert np.isnan(res[0, 1])
    assert np.isnan(res).sum() == 1
