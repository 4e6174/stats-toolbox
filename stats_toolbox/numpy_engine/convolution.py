"""Convolution of independent variables, from densities or characteristic functions sampled on a grid.

Convention of the numpy engine, different from the broadcasting rule of the distributions: axis 0 is the axis
of the grid points, and the following axes (m1,...,mN) are batch axes. To feed these functions from a
distribution, evaluate it on a grid with len(dist.shape) unit axes on the right, with as_grid_points from
stats_toolbox.distribution: dist.cf(as_grid_points(grid.t, dist)).
"""

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.errors import GridError, InvalidArgumentError, ShapeError
from stats_toolbox.numpy_engine.fourier import FourierGrid, cf_to_pdf, pdf_to_cf


def _check_batch_axis(ndim: int, axis: int) -> int:
    """Normalize axis, and check that it is a batch axis (not the grid axis 0)"""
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
    """Grid of the sum: the summed axis is removed from the batch of the grid, aligned on the right of the values.
    The grid must be the same for all the summed variables."""

    def drop(a: NDArray) -> NDArray:
        if a.ndim < ndim - axis:  # the batch of the grid does not reach the summed axis
            return a
        if a.shape[axis - ndim] != 1:
            raise GridError("All the summed variables must share the same grid")
        return np.squeeze(a, axis=axis - ndim)

    return FourierGrid(drop(grid.x0), drop(grid.dx), grid.n)


def convolve_cf_values(cf_values: NDArray, axis: int = -1) -> NDArray:
    """Characteristic function of a sum of independent variables: product of the cf along a batch axis.

    Args:
        cf_values (NDArray): Values of the cf of each variable on the same frequency grid. Shape (n,...),
            axis 0 being the grid axis
        axis (int): Batch axis indexing the variables to sum. Cannot be the grid axis 0. The axis is removed
            from the result.
    """
    cf_values = np.asarray(cf_values)
    axis = _check_batch_axis(cf_values.ndim, axis)
    return np.prod(cf_values, axis=axis)


def convolve_pdf_values(
    pdf_values: NDArray, grid: FourierGrid, axis: int = -1
) -> NDArray:
    """Density of a sum of independent variables, from the densities of each variable sampled on a common grid.

    The densities are mapped to characteristic functions (pdf_to_cf), multiplied, and mapped back (cf_to_pdf).
    The result is expressed on grid.x and is not clipped: values can be slightly negative.

    No parameter is chosen here. The grid must be set by the caller, so that:
    - the densities are negligible outside the grid, as they are truncated by pdf_to_cf;
    - the grid covers the support of the sum, otherwise the mass wraps around from one edge to the other;
    - dx is small enough for the cf of every variable to vanish at the Nyquist frequency.

    Args:
        pdf_values (NDArray): Values of the density of each variable on grid.x. Shape (n,...), axis 0 being
            the grid axis
        grid (FourierGrid): Common grid of the densities and of the result. Its batch is aligned on the right of the
            batch of the values, summed axis included, where it must have size 1 (or be absent): all the variables
            share the same grid. For example, values (n,3,4) summed on axis -1 take a grid of batch (3,1).
        axis (int): Batch axis indexing the variables to sum. Cannot be the grid axis 0. The axis is removed
            from the result.
    """
    pdf_values = np.asarray(pdf_values)
    axis = _check_batch_axis(pdf_values.ndim, axis)
    cf_values = pdf_to_cf(pdf_values, grid)
    summed = convolve_cf_values(cf_values, axis=axis)
    return cf_to_pdf(summed, _grid_without_axis(grid, pdf_values.ndim, axis))
