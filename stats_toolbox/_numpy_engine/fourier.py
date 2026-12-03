"""Continuous Fourier transform of functions sampled on regular grids, computed by FFT.

Conventions:
- transform: F(t) = integral of f(x) e^{itx} dx, the sign of the characteristic functions of probability;
- inverse: f(x) = 1 / (2 pi) * integral of F(t) e^{-itx} dt.

The functions can be complex. The transform is exact for the periodized function: f must be negligible outside the
grid [x0, x0 + n * dx), otherwise its values wrap around from one edge to the other, and F must be negligible
beyond the Nyquist frequency pi / dx.

Convention of the numpy engine: axis 0 is the axis of the grid points, and the following axes (m1,...,mN) are batch
axes, broadcasting with the batch of the grid.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.errors import BroadcastError, GridError, ShapeError


def _expand_to_batch(a: NDArray, batch_ndim: int, has_grid_axis: bool) -> NDArray:
    """Left-pad the batch axes of a to batch_ndim, adding a unit grid axis in front if it has none."""
    grid_shape, batch = (a.shape[:1], a.shape[1:]) if has_grid_axis else ((1,), a.shape)
    return a.reshape(grid_shape + (1,) * (batch_ndim - len(batch)) + batch)


@dataclass(frozen=True)
class FourierGrid:
    """Regular grid of n points x0 + dx * k, with its dual frequency grid for the Fourier transform.

    The width n * dx must cover the region where the function is not negligible, otherwise its values wrap around
    from one edge to the other. The step dx must be small enough for the transform to vanish at pi / dx.

    Args:
        x0 (float | NDArray): Start of the grid. Scalar, or broadcastable with dx for a grid per element.
        dx (float | NDArray): Step of the grid, strictly positive.
        n (int): Number of points, at least 2.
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
        """Shape of the batch carried by the grid, () if x0 and dx are scalars."""
        return np.broadcast_shapes(self.x0.shape, self.dx.shape)

    @property
    def x(self) -> NDArray:
        """Grid points. Shape (n, *batch_shape)."""
        k = np.arange(self.n, dtype=np.float64)
        k = k.reshape((self.n,) + (1,) * len(self.batch_shape))
        return self.x0 + self.dx * k

    @property
    def t(self) -> NDArray:
        """Frequencies dual to x, in FFT ordering. Shape (n, *batch_shape)."""
        freq = np.fft.fftfreq(self.n)
        freq = freq.reshape((self.n,) + (1,) * len(self.batch_shape))
        return 2 * np.pi * freq / self.dx


def _prepare(
    values: NDArray, grid: FourierGrid
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Check values against grid, and return (values, t, x0, dx) with batch axes aligned for broadcasting."""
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


def sort_frequencies(values: NDArray) -> NDArray:
    """Sort values given on grid.t from the FFT ordering to increasing frequencies, along axis 0."""
    return np.fft.fftshift(values, axes=0)


def fourier_transform(values: NDArray, grid: FourierGrid) -> NDArray:
    """Fourier transform F(t) = integral of f(x) e^{itx} dx. Inverse of inverse_fourier_transform.

    Args:
        values (NDArray): Function f on grid.x, negligible outside the grid. Shape (n, m1, ..., mN), the batch axes
            broadcasting with those of the grid.
        grid (FourierGrid): Grid of the function.

    Returns:
        NDArray: Complex transform on grid.t, in FFT ordering: sort it with sort_frequencies.
            Shape (n, m1, ..., mN) broadcast with the batch of the grid.
    """
    function, t, x0, dx = _prepare(values, grid)
    # ifft carries a 1/n factor, with the opposite sign of the exponent compared to inverse_fourier_transform
    return np.fft.ifft(function, axis=0) * grid.n * dx * np.exp(1j * t * x0)


def inverse_fourier_transform(values: NDArray, grid: FourierGrid) -> NDArray:
    """Inverse Fourier transform f(x) = 1 / (2 pi) * integral of F(t) e^{-itx} dt. Inverse of fourier_transform.

    Args:
        values (NDArray): Transform F on grid.t, in FFT ordering, negligible beyond pi / grid.dx.
            Shape (n, m1, ..., mN), the batch axes broadcasting with those of the grid.
        grid (FourierGrid): Grid of the function.

    Returns:
        NDArray: Complex function on grid.x. Take its real part when the function is known to be real.
            Shape (n, m1, ..., mN) broadcast with the batch of the grid.
    """
    transform, t, x0, dx = _prepare(values, grid)
    return np.fft.fft(transform * np.exp(-1j * t * x0), axis=0) / (grid.n * dx)
