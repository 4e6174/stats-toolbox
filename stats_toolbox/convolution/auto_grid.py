"""Automatic choice of the grid of a convolution."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import (
    GridError,
    InvalidArgumentError,
    UnsupportedOperationError,
)
from stats_toolbox.typing import Shape

Interval = tuple[NDArray, NDArray]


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
