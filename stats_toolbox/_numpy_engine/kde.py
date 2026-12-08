"""Gaussian kernel density estimate on a regular grid, by linear binning and FFT.

Convention of the numpy engine: axis 0 is the axis of the grid points or of the samples, and the following axes
(m1,...,mN) are batch axes.
"""

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.fourier import (
    FourierGrid,
    fourier_transform,
    inverse_fourier_transform,
    sort_frequencies,
)


def linear_binning(samples: NDArray, x0: NDArray, dx: NDArray, n: int) -> NDArray:
    """Spread each sample on the two grid points around it, in proportion to its proximity to each.

    The weights sum to 1 and keep the mean of the samples. The samples must lie in [x0, x0 + (n - 1) * dx].

    Args:
        samples (NDArray): Samples. Shape (n_samples, m1, ..., mN).
        x0 (NDArray): Start of the grids. Shape (m1, ..., mN) or scalar.
        dx (NDArray): Step of the grids. Shape (m1, ..., mN) or scalar.
        n (int): Number of grid points, at least 2.

    Returns:
        NDArray: Weights on the grids x0 + dx * k, k < n. Shape (n, m1, ..., mN).
    """
    n_samples, batch = samples.shape[0], samples.shape[1:]
    position = (samples - x0) / dx
    lower = np.clip(np.floor(position), 0, n - 2).astype(np.intp)
    upper_weight = position - lower
    # One bincount for the whole batch: element b has its grid on the indexes [n * b, n * (b + 1))
    offset = n * np.arange(np.prod(batch, dtype=int)).reshape(batch)
    index = (lower + offset).ravel()
    weights = np.bincount(
        np.concatenate([index, index + 1]),
        weights=np.concatenate([(1 - upper_weight).ravel(), upper_weight.ravel()]),
        minlength=offset.size * n,
    )
    return weights.reshape(batch + (n,)).transpose(-1, *range(len(batch))) / n_samples


def gaussian_kde_on_grid(
    samples: NDArray,
    kernel_std: NDArray,
    x0: NDArray,
    dx: NDArray,
    n: int,
    cf_padding: int,
) -> tuple[NDArray, NDArray, NDArray]:
    """Density estimate with a gaussian kernel, on the grids x0 + dx * k, k < n.

    The binned samples are convolved with the kernel in the Fourier domain, where the cf of the kernel is known in
    closed form. The grid must hold the samples and the tails of the kernel, and dx must be small compared to the
    bandwidth.

    Args:
        samples (NDArray): Samples. Shape (n_samples, m1, ..., mN).
        kernel_std (NDArray): Bandwidth. Shape (m1, ..., mN) or scalar.
        x0 (NDArray): Start of the grids. Shape (m1, ..., mN) or scalar.
        dx (NDArray): Step of the grids. Shape (m1, ..., mN) or scalar.
        n (int): Number of grid points.
        cf_padding (int): Zero-padding factor of the transform, at least 2 to avoid the wrap-around of the density.

    Returns:
        tuple[NDArray, NDArray, NDArray]: Density on the grid, shape (n, m1, ..., mN), then the increasing
            frequencies and the cf values on them, shape (n * cf_padding, m1, ..., mN).
    """
    masses = linear_binning(samples, x0, dx, n)
    padding = [(0, n * (cf_padding - 1))] + [(0, 0)] * (masses.ndim - 1)
    grid = FourierGrid(x0=x0, dx=dx, n=n * cf_padding)
    # The transform integrates f dx: the masses are given as a density
    binned_cf = fourier_transform(np.pad(masses, padding) / dx, grid)
    cf = binned_cf * np.exp(-((kernel_std * grid.t) ** 2) / 2)
    # The clip removes the rounding noise of the FFT
    pdf = np.maximum(inverse_fourier_transform(cf, grid).real[:n], 0)
    t = np.broadcast_to(grid.t, cf.shape)
    return pdf, sort_frequencies(t), sort_frequencies(cf)
