"""Convolution of independent variables on arrays: densities and characteristic functions sampled on a grid.

Advanced API: prefer stats_toolbox.convolution.convolve, which takes distributions and returns a distribution.
These functions are for values that do not come from a distribution, or to control each step of the computation.

The Fourier transform of a density is its characteristic function, so fourier_transform turns densities into
characteristic functions, and inverse_fourier_transform turns them back into densities: take the real part of its
complex output.

Convention, different from the broadcasting rule of the distributions: axis 0 is the axis of the grid points, and
the following axes (m1,...,mN) are batch axes, aligned on the right with the batch of the grid. To feed these
functions from a distribution, evaluate it on the grid with len(dist.shape) unit axes on the right, with
as_grid_points from stats_toolbox.distribution: dist.cf(as_grid_points(grid.t, dist)) has shape (n, *dist.shape).

Choice of the grid: its width n * dx must cover the support of the densities and of their sum, otherwise the mass
wraps around from one edge to the other, and its step dx must be small enough for the characteristic functions to
vanish at pi / dx.
"""

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.fourier import (
    FourierGrid,
    fourier_transform,
    inverse_fourier_transform,
    sort_frequencies,
)
from stats_toolbox.errors import GridError, InvalidArgumentError, ShapeError

__all__: list[str] = [
    "FourierGrid",
    "convolve_cf_values",
    "convolve_pdf_values",
    "fourier_transform",
    "inverse_fourier_transform",
    "sort_frequencies",
]


def _check_batch_axis(ndim: int, axis: int) -> int:
    """Normalize axis, and check that it is a batch axis (not the grid axis 0)."""
    if not -ndim <= axis < ndim:
        raise ShapeError(
            f"Axis {axis} is out of bounds for an array of dimension {ndim}"
        )
    axis = axis % ndim
    if axis == 0:
        raise InvalidArgumentError(
            "Axis 0 is the grid axis: the convolution must be done along a batch axis"
        )
    return axis


def _grid_without_axis(grid: FourierGrid, ndim: int, axis: int) -> FourierGrid:
    """Grid of the sum: the common grid, with the summed axis removed from its batch."""

    def drop(a: NDArray) -> NDArray:
        if a.ndim < ndim - axis:  # the batch of the grid does not reach the summed axis
            return a
        if a.shape[axis - ndim] != 1:
            raise GridError("All the summed variables must share the same grid")
        return np.squeeze(a, axis=axis - ndim)

    return FourierGrid(drop(grid.x0), drop(grid.dx), grid.n)


def convolve_cf_values(cf_values: NDArray, axis: int = -1) -> NDArray:
    """Characteristic function of a sum of independent variables, product of their characteristic functions.

    Math:
        phi_{X+Y}(t) = phi_X(t) * phi_Y(t)

    Args:
        cf_values (NDArray): Characteristic functions of the variables on a common frequency grid. Shape (n, ...),
            axis 0 being the grid axis.
        axis (int): Batch axis indexing the variables to sum. Cannot be 0.

    Returns:
        NDArray: Characteristic function of the sum. Shape of cf_values without axis.
    """
    cf_values = np.asarray(cf_values)
    axis = _check_batch_axis(cf_values.ndim, axis)
    return np.prod(cf_values, axis=axis)


def convolve_pdf_values(
    pdf_values: NDArray, grid: FourierGrid, axis: int = -1
) -> NDArray:
    """Density of a sum of independent variables, from their densities on a common grid.

    The grid must cover both the densities and the support of the sum: see the module docstring for its choice.
    The result is not clipped and can be slightly negative.

    Math:
        f_{X+Y} = f_X * f_Y, computed as the inverse transform of phi_X * phi_Y

    Args:
        pdf_values (NDArray): Densities of the variables on grid.x. Shape (n, ...), axis 0 being the grid axis.
        grid (FourierGrid): Common grid of the densities and of the result. Its batch, aligned on the right of
            the values, must have size 1 (or be absent) on the summed axis.
        axis (int): Batch axis indexing the variables to sum. Cannot be 0.

    Returns:
        NDArray: Density of the sum on grid.x. Shape of pdf_values without axis.
    """
    pdf_values = np.asarray(pdf_values)
    axis = _check_batch_axis(pdf_values.ndim, axis)
    cf_values = fourier_transform(pdf_values, grid)
    summed = convolve_cf_values(cf_values, axis=axis)
    # The density is real: drop the imaginary part, rounding noise of the FFT
    return inverse_fourier_transform(
        summed, _grid_without_axis(grid, pdf_values.ndim, axis)
    ).real
