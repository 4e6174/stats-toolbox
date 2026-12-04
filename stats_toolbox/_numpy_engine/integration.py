"""Integration of functions sampled on grids, by the trapezoidal rule.

The trapezoidal rule integrates exactly the piecewise linear interpolation of the values, as built by
linear_interpolation: a function normalized here integrates to 1 once interpolated.

Convention of the numpy engine: axis 0 is the axis of the grid points, and the following axes (m1,...,mN) are batch
axes. The grid x has shape (n,), shared by all elements of y, or the shape of y.
"""

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.utils import append_unit_axes
from stats_toolbox.errors import GridError


def cumulative_trapezoid(y: NDArray, x: NDArray) -> NDArray:
    """Integral of the linear interpolation of y from the first grid point, at each grid point.

    Args:
        y (NDArray): Values on x. Shape (n, m1, ..., mN).
        x (NDArray): Grid, increasing along axis 0. Shape (n,) or (n, m1, ..., mN).

    Returns:
        NDArray: Integrals, 0 at the first grid point. Shape of y.
    """
    dx = np.diff(x, axis=0)
    dx = append_unit_axes(dx, y.ndim - x.ndim)
    steps = (y[1:] + y[:-1]) / 2 * dx
    return np.concatenate([np.zeros_like(y[:1]), np.cumsum(steps, axis=0)], axis=0)


def trapezoid_values(y: NDArray) -> NDArray:
    """Values of y weighted for a sum that equals the trapezoidal integral: the first and last points count for half.

    A plain sum `dx * y.sum(axis=0)` counts the end points fully. It differs from the trapezoidal integral by
    `dx * (y[0] + y[-1]) / 2`, which matters when the mass sits on an end point, such as an atom of a distribution
    censored at the bound of its grid. Summing `trapezoid_values(y)` instead, as `fourier_transform` does, gives
    the transform of the same function as `cumulative_trapezoid` integrates, so that the transform at frequency 0 is
    the integral that `normalize_with_antiderivative` sets to 1.

    Args:
        y (NDArray): Values on a regular grid. Shape (n, m1, ..., mN), n at least 2.

    Returns:
        NDArray: A copy of y, with the first and last points along axis 0 halved. Shape of y.
    """
    weighted = np.array(y, copy=True)
    weighted[0] *= 0.5
    weighted[-1] *= 0.5
    return weighted


def normalize_with_antiderivative(y: NDArray, x: NDArray) -> tuple[NDArray, NDArray]:
    """Normalize y so that its linear interpolation integrates to 1, and return its antiderivative from the first point.

    Both are divided by the same factor, the total integral of y: the antiderivative goes from 0 to exactly 1.

    Args:
        y (NDArray): Values on x. Shape (n, m1, ..., mN).
        x (NDArray): Grid, increasing along axis 0. Shape (n,) or (n, m1, ..., mN).

    Returns:
        tuple[NDArray, NDArray]: Normalized values and their cumulative integral at each grid point, both of the
            shape of y.

    Raises:
        GridError: If the integral is not strictly positive for some element.
    """
    antiderivative = cumulative_trapezoid(y, x)
    total = antiderivative[-1]
    if not np.all(total > 0):
        raise GridError(
            f"Expected a strictly positive integral on the grid, "
            f"got {np.count_nonzero(~(total > 0))} element(s) with a non positive integral"
        )
    return y / total, antiderivative / total
