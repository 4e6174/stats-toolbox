"""Shape contract of the numpy engine: accepted and refused shapes.

The axis of the points is never guessed: a 1D grid accepts values of any shape, a grid (n_grid, m1, ..., mN)
requires values of shape exactly (n_values, m1, ..., mN). No computed value is checked here, see
test_numpy_engine_values.py.
"""

import numpy as np
import pytest

from stats_toolbox.numpy_engine.checks import NumpyEngineError
from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.numpy_engine.utils import (
    count_lower_grid_points,
    multi_dim_index_search,
    multi_dim_value_search,
)

GRID_1D = np.linspace(0.0, 10.0, 11)  # (11,)
GRID_3 = np.stack([GRID_1D, 2 * GRID_1D, GRID_1D + 1], axis=1)  # (11, 3)

SHAPES_ON_1D_GRID = [(), (5,), (5, 3)]
ACCEPTED_ON_GRID_3 = [(5, 3), (1, 3), (0, 3)]
REFUSED_ON_GRID_3 = [(3,), (), (5, 1), (2, 5, 3)]


def _values(shape):
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


def _indexes(shape):
    return np.random.default_rng(0).integers(0, 10, size=shape)


# Search tools


@pytest.mark.parametrize("shape", SHAPES_ON_1D_GRID)
def test_search_on_1d_grid_accepts_any_shape(shape):
    """On a 1D grid, the index and value searches accept values of any shape and keep it."""
    results = multi_dim_index_search(_values(shape), GRID_1D)
    assert results.indexes.shape == shape
    assert results.outside_values.shape == shape
    assert multi_dim_value_search(_indexes(shape), GRID_1D).shape == shape


@pytest.mark.parametrize("shape", ACCEPTED_ON_GRID_3)
def test_search_on_batched_grid_accepts_points_axis(shape):
    """On a grid (n_grid, 3), the searches accept values (n_values, 3), including n_values = 0 or 1."""
    results = multi_dim_index_search(_values(shape), GRID_3)
    assert results.indexes.shape == shape
    assert results.outside_values.shape == shape
    assert multi_dim_value_search(_indexes(shape), GRID_3).shape == shape


@pytest.mark.parametrize("make_checks", [False, True])
@pytest.mark.parametrize("shape", REFUSED_ON_GRID_3)
def test_search_on_batched_grid_refuses_other_shapes(shape, make_checks):
    """On a grid (n_grid, 3), any other shape of values raises, even with make_checks=False."""
    with pytest.raises(NumpyEngineError):
        multi_dim_index_search(_values(shape), GRID_3, make_checks=make_checks)
    with pytest.raises(NumpyEngineError):
        multi_dim_value_search(_indexes(shape), GRID_3, make_checks=make_checks)


def test_count_lower_grid_points_empty_values():
    """Counting on a per-element grid with no values gives an empty int64 array."""
    res = count_lower_grid_points(np.zeros((0, 3)), GRID_3)
    assert res.shape == (0, 3)
    assert res.dtype == np.int64


# LinearInterpolator


@pytest.mark.parametrize("make_checks", [False, True])
@pytest.mark.parametrize("x_grid", [GRID_1D, GRID_3], ids=["shared", "per_element"])
def test_interpolator_on_batched_y_grid(x_grid, make_checks):
    """With a y grid (n_grid, 3), x must have the shape (n_values, 3), even when the x grid is shared."""
    interpolator = LinearInterpolator(x_grid, GRID_3, make_checks=make_checks)
    for shape in ACCEPTED_ON_GRID_3:
        assert interpolator(_values(shape)).shape == shape
    for shape in REFUSED_ON_GRID_3:
        # A shared x grid does not relax the contract: the y grid sets the shape of x
        with pytest.raises(NumpyEngineError):
            interpolator(_values(shape))


@pytest.mark.parametrize("shape", SHAPES_ON_1D_GRID)
def test_interpolator_on_1d_grids_accepts_any_shape(shape):
    """With 1D grids, the interpolator accepts x of any shape and keeps it."""
    interpolator = LinearInterpolator(GRID_1D, 2 * GRID_1D)
    assert np.shape(interpolator(_values(shape))) == shape
