"""Fourier transforms between densities and characteristic functions on regular grids.

Convention of the numpy engine, different from the broadcasting rule of the distributions: axis 0 is the axis
of the grid points, and the following axes (m1,...,mN) are batch axes. To feed these functions from a
distribution, evaluate it on a grid with len(dist.shape) unit axes on the right, with as_grid_points from
stats_toolbox.distribution: dist.cf(as_grid_points(grid.t, dist)).
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.errors import BroadcastError, GridError, ShapeError


def _expand_to_batch(a: NDArray, batch_ndim: int, has_grid_axis: bool) -> NDArray:
    """Left-pad the batch axes of a, to broadcast against an array of shape (n,m1,...,mN).
    A unit grid axis is added in front of a if it has none."""
    grid_shape, batch = (a.shape[:1], a.shape[1:]) if has_grid_axis else ((1,), a.shape)
    return a.reshape(grid_shape + (1,) * (batch_ndim - len(batch)) + batch)


@dataclass(frozen=True)
class FourierGrid:
    """Regular grid of n points x0 + dx * k, with the dual frequency grid used by the FFT inversion.

    The grid trades off two constraints:
    - its width n * dx must cover the useful support of the density, otherwise the mass wraps around from
      one edge to the other (periodization);
    - dx must be small enough for the characteristic function to vanish at the Nyquist frequency,
      i.e. |phi(pi / dx)| ~ 0.

    Args:
        x0 (float | NDArray): Start of the grid. Scalar, or broadcastable with dx for a grid per element
        dx (float | NDArray): Step of the grid, strictly positive
        n (int): Number of points, at least 2
    """

    x0: float | NDArray
    dx: float | NDArray
    n: int

    def __post_init__(self):
        # Frozen dataclass: attributes are converted through object.__setattr__
        object.__setattr__(self, "x0", np.asarray(self.x0, dtype=np.float64))
        object.__setattr__(self, "dx", np.asarray(self.dx, dtype=np.float64))
        if not np.all(self.dx > 0):
            raise GridError("Grid step must be strictly positive")
        if self.n < 2:
            raise GridError("Grid must contain at least 2 points")

    @property
    def batch_shape(self) -> tuple[int, ...]:
        """Shape of the batch carried by the grid, () if x0 and dx are scalars"""
        return np.broadcast_shapes(self.x0.shape, self.dx.shape)

    @property
    def x(self) -> NDArray:
        """Grid points. Shape (n,) or (n,m1,...,mN) if x0 or dx are arrays"""
        k = np.arange(self.n, dtype=np.float64)
        k = k.reshape((self.n,) + (1,) * len(self.batch_shape))
        return self.x0 + self.dx * k

    @property
    def t(self) -> NDArray:
        """Frequencies dual to x, in FFT ordering. Shape (n,) or (n,m1,...,mN) if x0 or dx are arrays"""
        freq = np.fft.fftfreq(self.n)
        freq = freq.reshape((self.n,) + (1,) * len(self.batch_shape))
        return 2 * np.pi * freq / self.dx


def _prepare(
    values: NDArray, grid: FourierGrid
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Validate values against grid, and return (values, t, x0, dx) with batch axes aligned for broadcasting"""
    values = np.asarray(values)
    if values.ndim < 1 or values.shape[0] != grid.n:
        raise ShapeError(
            f"Values must have {grid.n} points on axis 0, got shape {values.shape}"
        )
    try:
        target_shape = np.broadcast_shapes(grid.batch_shape, values.shape[1:])
    except ValueError as e:
        raise BroadcastError(
            f"Batch shape {values.shape[1:]} of the values is not compatible with the one of the grid "
            f"{grid.batch_shape}"
        ) from e
    batch_ndim = len(target_shape)
    return (
        _expand_to_batch(values, batch_ndim, has_grid_axis=True),
        _expand_to_batch(grid.t, batch_ndim, has_grid_axis=True),
        _expand_to_batch(grid.x0, batch_ndim, has_grid_axis=False),
        _expand_to_batch(grid.dx, batch_ndim, has_grid_axis=False),
    )


def cf_to_pdf(cf_values: NDArray, grid: FourierGrid) -> NDArray:
    """Density on grid.x obtained by FFT inversion of characteristic function values. Shape (n,m1,...,mN)

    The inversion is a Riemann sum of the inversion formula, and is not clipped: values can be slightly negative.

    Args:
        cf_values (NDArray): Values of the characteristic function on grid.t, in FFT ordering. Shape (n,m1,...,mN),
            axis 0 being the grid axis. The batch axes (m1,...,mN) are broadcast against those of the grid.
        grid (FourierGrid): Grid of the x values on which the density is computed
    """
    phi, t, x0, dx = _prepare(cf_values, grid)
    return np.fft.fft(phi * np.exp(-1j * t * x0), axis=0).real / (grid.n * dx)


def pdf_to_cf(pdf_values: NDArray, grid: FourierGrid) -> NDArray:
    """Characteristic function on grid.t obtained by FFT of density values. Shape (n,m1,...,mN)

    Inverse of cf_to_pdf: the integral of the density times exp(itx) is approximated by a Riemann sum.
    The values are in FFT ordering, as grid.t. Use np.fft.fftshift on both to get increasing frequencies,
    with axes=0: without it, the batch axes are shifted too and the elements are silently permuted.

    Args:
        pdf_values (NDArray): Values of the density on grid.x. Shape (n,m1,...,mN), axis 0 being the grid axis.
            The batch axes (m1,...,mN) are broadcast against those of the grid. The mass of the density must be
            contained in the grid, as it is truncated outside.
        grid (FourierGrid): Grid of the x values on which the density is evaluated
    """
    f, t, x0, dx = _prepare(pdf_values, grid)
    # ifft carries a 1/n factor, with the opposite sign of the exponent compared to cf_to_pdf
    return np.fft.ifft(f, axis=0) * grid.n * dx * np.exp(1j * t * x0)
