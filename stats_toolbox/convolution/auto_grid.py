"""Automatic choice of the grid of a convolution."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape
from stats_toolbox.convolution.arrays import FourierGrid, fourier_transform
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import (
    GridError,
    InvalidArgumentError,
    UnsupportedOperationError,
)
from stats_toolbox.typing import Shape

Interval = tuple[NDArray, NDArray]

# Points of the interval [t, 2t] where the characteristic functions are evaluated to find the cutoff frequency
N_CUTOFF_POINTS = 64

# Fraction of the frequencies, from the Nyquist frequency, where the transform of a sampled density is checked
CHECKED_FREQUENCIES = 0.25

# Initial step of the search by sampling the densities, in standard deviations
INITIAL_STEP_STD = 1 / 20


def auto_grid(
    dists: Sequence[Distribution],
    via: Literal["cf", "pdf"] = "cf",
    *,
    n_std: float = 5.0,
    tail_mass: float = 1e-8,
    cf_tol: float = 1e-4,
    max_n: int = 2**20,
) -> FourierGrid:
    """Grid of the convolution of distributions, computed from their quantiles, moments and characteristic functions.

    Use it with the same via as convolve: convolve(dists, auto_grid(dists)). The grid has one x0 and dx per element
    of the result when they differ, and a power of 2 of points common to all.

    The grid covers the interval of grid_extent. Its step is pi / t_max, where t_max is a frequency beyond which the
    characteristic functions are below cf_tol: their product with via="cf", and the largest of them with
    via="pdf", since each sampled density folds its own spectrum. Inputs without a characteristic function (via="pdf"
    only) are handled by halving the step until the Fourier transform of their sampled density is below cf_tol on
    the last quarter of the frequencies.

    Args:
        dists (Sequence[Distribution]): Distributions to sum, at least one.
        via (Literal["cf", "pdf"]): Route of the convolution the grid is meant for.
        n_std (float): Half-width of the interval of the moments, in standard deviations.
        tail_mass (float): Mass allowed outside the interval of the quantiles.
        cf_tol (float): Level below which the characteristic functions are considered to vanish.
        max_n (int): Maximum number of points.

    Returns:
        FourierGrid: Grid for convolve.

    Raises:
        UnsupportedOperationError: If the extent cannot be chosen (no icdf, nor mean and var), or an input has no
            characteristic function with via="cf".
        GridError: If the interval is empty or not finite, or if the grid would exceed max_n points. The cause is
            then probably an atom, or a cf_tol too small: build the grid manually.
    """
    dists = tuple(dists)
    if not cf_tol > 0:
        raise InvalidArgumentError(f"cf_tol must be strictly positive, got {cf_tol}")
    if max_n < 2:
        raise InvalidArgumentError(f"max_n must be at least 2, got {max_n}")
    lo, hi = grid_extent(dists, via, n_std, tail_mass)

    with_cf = [dist for dist in dists if _provides_cf(dist)]
    without_cf = [dist for dist in dists if not _provides_cf(dist)]
    if without_cf and via == "cf":
        raise UnsupportedOperationError(
            f"The characteristic function is not available for {type(without_cf[0]).__name__}: "
            "use via='pdf'"
        )

    steps = []
    if with_cf:
        std = _std_of_sum(dists, lo.shape)
        t_max = _cutoff_frequency(with_cf, via, lo, hi, std, cf_tol, max_n)
        steps.append(np.pi / t_max)
    if without_cf:
        steps.append(
            _sampled_density_step(without_cf, lo, hi, n_std, tail_mass, cf_tol, max_n)
        )
    dx = np.min(steps, axis=0)

    n = _n_points(hi - lo, dx)
    if n > max_n:
        raise GridError(
            f"The grid would need {n} points, above max_n={max_n}: the cause is probably an atom, or a cf_tol "
            "too small. Build the FourierGrid manually"
        )
    x0 = (lo + hi) / 2 - n * dx / 2
    return FourierGrid(_scalar_if_uniform(x0), _scalar_if_uniform(dx), n)


def grid_extent(
    dists: Sequence[Distribution],
    via: Literal["cf", "pdf"],
    n_std: float,
    tail_mass: float,
) -> Interval:
    """Interval [lo, hi] that the grid of the convolution must cover, for each element of the result.

    It is the union of two intervals, each available when all the inputs provide what it needs:
    - quantiles, with icdf: [sum_i q_i(eps), sum_i q_i(1 - eps)] with eps = tail_mass / (2k), so that the mass of the
      sum outside is at most tail_mass (union bound);
    - moments, with mean and var: sum_i mean_i +- n_std * sqrt(sum_i var_i).
    With via="pdf", the interval also covers each input, by the same criteria: the densities are sampled on the grid.

    Args:
        dists (Sequence[Distribution]): Distributions to sum, at least one.
        via (Literal["cf", "pdf"]): Route of the convolution.
        n_std (float): Half-width of the moments interval, in standard deviations. Strictly positive.
        tail_mass (float): Mass allowed outside the quantiles interval, in (0, 1).

    Returns:
        Interval: lo and hi, of the shape of the result.

    Raises:
        UnsupportedOperationError: If the inputs provide neither icdf, nor mean and var.
        GridError: If the interval of an element is empty or not finite.
    """
    dists = tuple(dists)
    if len(dists) == 0:
        raise InvalidArgumentError("The convolution needs at least one distribution")
    if via not in ("cf", "pdf"):
        raise InvalidArgumentError(f"via must be 'cf' or 'pdf', got {via!r}")
    if not n_std > 0:
        raise InvalidArgumentError(f"n_std must be strictly positive, got {n_std}")
    if not 0 < tail_mass < 1:
        raise InvalidArgumentError(f"tail_mass must be in (0, 1), got {tail_mass}")

    shape = broadcast_with_shape(
        [dist.shape for dist in dists],
        [f"distribution {i} ({type(dist).__name__})" for i, dist in enumerate(dists)],
    )
    intervals = [_sum_interval(dists, shape, n_std, tail_mass)]
    if intervals[0] is None:
        raise UnsupportedOperationError(
            "The grid cannot be chosen automatically: the distributions do not all provide icdf, "
            "nor mean and var. Build the FourierGrid manually"
        )
    if via == "pdf":
        for dist in dists:
            interval = _sum_interval((dist,), shape, n_std, tail_mass)
            if interval is not None:
                intervals.append(interval)

    lo = np.min([interval[0] for interval in intervals], axis=0)
    hi = np.max([interval[1] for interval in intervals], axis=0)
    if not np.all(np.isfinite(lo) & np.isfinite(hi) & (hi > lo)):
        raise GridError(
            "The support of the sum has a zero or infinite width for some element: "
            "build the FourierGrid manually"
        )
    return lo, hi


def _sum_interval(
    dists: tuple[Distribution, ...], shape: Shape, n_std: float, tail_mass: float
) -> Interval | None:
    """Union of the quantiles and moments intervals of the sum of dists, None if neither is available."""
    candidates = [
        _quantiles_interval(dists, shape, tail_mass),
        _moments_interval(dists, shape, n_std),
    ]
    available = [interval for interval in candidates if interval is not None]
    if not available:
        return None
    return (
        np.min([interval[0] for interval in available], axis=0),
        np.max([interval[1] for interval in available], axis=0),
    )


def _quantiles_interval(
    dists: tuple[Distribution, ...], shape: Shape, tail_mass: float
) -> Interval | None:
    """[sum q_i(eps), sum q_i(1 - eps)], eps = tail_mass / (2k), None if an input has no icdf."""
    eps = tail_mass / (2 * len(dists))
    try:
        lower = [np.broadcast_to(dist.icdf(eps), shape) for dist in dists]
        upper = [np.broadcast_to(dist.icdf(1 - eps), shape) for dist in dists]
    except UnsupportedOperationError:
        return None
    return np.sum(lower, axis=0), np.sum(upper, axis=0)


def _moments_interval(
    dists: tuple[Distribution, ...], shape: Shape, n_std: float
) -> Interval | None:
    """sum mean_i +- n_std * sqrt(sum var_i), None if an input has no mean or var."""
    try:
        mean = np.sum([np.broadcast_to(dist.mean, shape) for dist in dists], axis=0)
        var = np.sum([np.broadcast_to(dist.var, shape) for dist in dists], axis=0)
    except UnsupportedOperationError:
        return None
    half_width = n_std * np.sqrt(var)
    return mean - half_width, mean + half_width


def _provides_cf(dist: Distribution) -> bool:
    try:
        dist.cf(0.0)
    except UnsupportedOperationError:
        return False
    return True


def _std_of_sum(dists: tuple[Distribution, ...], shape: Shape) -> NDArray | None:
    """Standard deviation of the sum, None if an input has no var."""
    try:
        var = np.sum([np.broadcast_to(dist.var, shape) for dist in dists], axis=0)
    except UnsupportedOperationError:
        return None
    return np.sqrt(var)


def _cutoff_frequency(
    dists: list[Distribution],
    via: Literal["cf", "pdf"],
    lo: NDArray,
    hi: NDArray,
    std: NDArray | None,
    cf_tol: float,
    max_n: int,
) -> NDArray:
    """Frequency t, per element, beyond which the characteristic functions are below cf_tol.

    Starts from 1 / std (2 pi / (hi - lo) without it), and doubles t while the maximum on [t, 2t] exceeds cf_tol.
    The search stops at the frequency where the grid exceeds max_n points: auto_grid then raises.
    """
    width = hi - lo
    t = 2 * np.pi / width
    if std is not None:
        t = np.where(std > 0, 1 / np.where(std > 0, std, 1.0), t)
    t_cap = 2 * np.pi * max_n / width
    levels = np.linspace(1.0, 2.0, N_CUTOFF_POINTS).reshape(
        (N_CUTOFF_POINTS,) + (1,) * t.ndim
    )
    combine = np.prod if via == "cf" else np.max
    while True:
        points = t * levels
        modulus = combine([np.abs(dist.cf(points)) for dist in dists], axis=0)
        exceeds = (modulus.max(axis=0) > cf_tol) & (t < t_cap)
        if not exceeds.any():
            return t
        t = np.where(exceeds, 2 * t, t)


def _sampled_density_step(
    dists: list[Distribution],
    lo: NDArray,
    hi: NDArray,
    n_std: float,
    tail_mass: float,
    cf_tol: float,
    max_n: int,
) -> NDArray:
    """Step dx, per element, at which the transform of the sampled densities of dists is below cf_tol.

    Starts from dx = std / 20, and halves dx where the transform exceeds cf_tol on the last quarter of the
    frequencies. The search stops when the grid exceeds max_n points: auto_grid then raises.
    """
    shape = lo.shape
    dx = np.min([_scale(dist, lo, hi, n_std, tail_mass) for dist in dists], axis=0)
    dx = dx * INITIAL_STEP_STD
    while True:
        n = _n_points(hi - lo, dx)
        if n > max_n:
            return dx
        grid = FourierGrid((lo + hi) / 2 - n * dx / 2, dx, n)
        checked = np.abs(np.fft.fftfreq(n)) >= 0.5 * (1 - CHECKED_FREQUENCIES)
        worst = np.max(
            [
                np.abs(
                    fourier_transform(
                        np.broadcast_to(dist.pdf(grid.x), (n, *shape)), grid
                    )[checked]
                ).max(axis=0)
                for dist in dists
            ],
            axis=0,
        )
        too_coarse = worst > cf_tol
        if not too_coarse.any():
            return dx
        dx = np.where(too_coarse, dx / 2, dx)


def _scale(
    dist: Distribution, lo: NDArray, hi: NDArray, n_std: float, tail_mass: float
) -> NDArray:
    """Standard deviation of dist, or when it has none the width of its interval over 2 n_std."""
    std = _std_of_sum((dist,), lo.shape)
    if std is not None:
        return std
    interval = _sum_interval((dist,), lo.shape, n_std, tail_mass)
    width = hi - lo if interval is None else interval[1] - interval[0]
    return width / (2 * n_std)


def _n_points(width: NDArray, dx: NDArray) -> int:
    """Smallest power of 2, at least 2, of points to cover width at step dx on every element."""
    n = np.max(np.ceil(width / dx))
    if not np.isfinite(n):
        raise GridError("The number of points of the grid is not finite")
    return 1 << (max(int(n), 2) - 1).bit_length()


def _scalar_if_uniform(a: NDArray) -> float | NDArray:
    """a as a scalar when it takes the same value on every element."""
    return float(a.flat[0]) if np.all(a == a.flat[0]) else a
