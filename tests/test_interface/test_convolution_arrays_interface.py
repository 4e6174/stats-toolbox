"""
Interface of stats_toolbox.convolution.arrays: exports, summed axis, and alignment of the grid batch.

Axis 0 is the grid axis, the following axes are batch axes, aligned on the right with the batch of the grid.
"""

import numpy as np
import pytest

from stats_toolbox import convolution
from stats_toolbox._numpy_engine import fourier
from stats_toolbox.convolution import arrays
from stats_toolbox.convolution.arrays import (
    FourierGrid,
    convolve_cf_values,
    convolve_pdf_values,
)
from stats_toolbox.errors import GridError, InvalidArgumentError, ShapeError

N = 16
GRID = FourierGrid(-4.0, 0.5, N)  # shared grid


def _values(shape):
    return np.random.default_rng(0).uniform(0.5, 9.5, size=shape)


# Exports


def test_public_exports():
    """arrays exposes the convolution functions and the objects of the Fourier engine, and convolution reexports
    FourierGrid."""
    assert set(arrays.__all__) == {
        "FourierGrid",
        "convolve_cf_values",
        "convolve_pdf_values",
        "fourier_transform",
        "inverse_fourier_transform",
        "sort_frequencies",
    }
    assert arrays.fourier_transform is fourier.fourier_transform
    assert arrays.inverse_fourier_transform is fourier.inverse_fourier_transform
    assert arrays.sort_frequencies is fourier.sort_frequencies
    assert convolution.FourierGrid is arrays.FourierGrid is fourier.FourierGrid


# Summed axis


@pytest.mark.parametrize("axis, expected", [(-1, (N, 2)), (1, (N, 4))])
def test_convolve_removes_the_summed_axis(axis, expected):
    """The summed batch axis is removed, the grid axis and the other batch axes are kept."""
    values = _values((N, 2, 4))
    assert convolve_cf_values(values, axis=axis).shape == expected
    assert convolve_pdf_values(values, GRID, axis=axis).shape == expected


@pytest.mark.parametrize(
    "axis, error", [(0, InvalidArgumentError), (3, ShapeError), (-4, ShapeError)]
)
def test_convolve_refuses_grid_axis_and_out_of_bounds(axis, error):
    """Axis 0 is the grid axis and cannot be summed, and an axis out of bounds raises."""
    with pytest.raises(error):
        convolve_cf_values(_values((N, 2, 4)), axis=axis)
    with pytest.raises(error):
        convolve_pdf_values(_values((N, 2, 4)), GRID, axis=axis)


def test_convolve_pdf_values_is_real():
    """The density of the sum is real: the imaginary part of the inverse transform is dropped."""
    assert np.isrealobj(convolve_pdf_values(_values((N, 2)), GRID))


# Grid batch


def test_convolve_pdf_values_grid_batch_is_aligned_on_the_values():
    """The grid batch is aligned on the values, summed axis included: (3, 1) is accepted for (n, 3, 4) summed on
    the last axis, but the grid cannot differ from one summed variable to another."""
    grid = FourierGrid(np.array([[-4.0], [-3.0], [-2.0]]), 0.5, N)
    assert convolve_pdf_values(_values((N, 3, 4)), grid).shape == (N, 3)
    with pytest.raises(GridError):
        convolve_pdf_values(_values((N, 3, 4)), FourierGrid(np.zeros((3, 4)), 0.5, N))
