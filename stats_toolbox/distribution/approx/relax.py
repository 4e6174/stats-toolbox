"""Completion of a distribution: the methods and properties it does not provide are approximated on a grid."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.distribution.approx._grid import (
    METHODS,
    PROPERTIES,
    _available,
    _check_arguments,
    _grid_approximation,
    _grid_cf,
    _grid_moments,
)
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.special import PlaceholderDistribution
from stats_toolbox.errors import UnsupportedOperationError
from stats_toolbox.typing import Shape

OUTSIDE = {  # behavior outside the grid, same as LinearApproxDistribution
    "pdf": {"outside": "fill", "fill_value": 0},
    "cdf": {"outside": "extrapolate"},
    "icdf": {"outside": "extrapolate"},
    "cf": {"outside": "fill", "fill_value": 0},
}


def _interpolated(
    x_grid: NDArray,
    y_grid: NDArray,
    shape: Shape,
    method: str,
    left_continuous: bool = False,
) -> Callable[[NDArray[np.float64]], NDArray]:
    """Piecewise linear method from its values on a grid, as LinearApproxDistribution.set_method."""
    x_grid = np.asarray(x_grid, dtype=np.float64)
    y_grid = np.asarray(y_grid, dtype=np.complex128 if method == "cf" else np.float64)
    interpolator = LinearInterpolator(x_grid, y_grid, left_continuous=left_continuous)
    outside = OUTSIDE[method]

    def func(x: NDArray[np.float64]) -> NDArray:
        n_lead = x.ndim - len(shape)
        lead, trailing = x.shape[:n_lead], x.shape[n_lead:]
        # int(np.prod(lead)) rather than reshape(-1, ...), which is ambiguous when a leading axis has size 0
        flat = x.reshape((int(np.prod(lead)), *trailing))
        res = interpolator(flat, **outside).reshape(x.shape)
        return np.clip(res, 0, 1) if method == "cdf" else res

    return func


def relax(
    dist: Distribution,
    *,
    n_points: int = 2**10,
    tail_mass: float = 1e-6,
    cf_step: float = 1e-3,
    min_width: float = 1e-6,
    cf_padding: int = 16,
) -> PlaceholderDistribution:
    """Relax a distribution into a continuous approximation of itself: the methods and properties it lacks are
    approximated on a grid.

    Those that dist provides are delegated to it unchanged. The others are built from a pivot (cdf and pdf on a
    regular grid covering all but tail_mass of the distribution) by piecewise linear interpolation, as
    LinearApproxDistribution, so that sample is available as soon as icdf is.

    Args:
        dist (Distribution): Distribution providing at least one of pdf, cdf, icdf and cf.
        n_points (int): Number of points of the grid.
        tail_mass (float): Total probability left outside of the grid, in (0, 1).
        cf_step (float): Step of the finite differences estimating mean and variance from the cf.
        min_width (float): Relative minimal width of the grid, for distributions concentrated on a point.
        cf_padding (int): Factor by which the pdf is zero-padded before the Fourier transform giving the cf. The
            frequencies of the cf are spaced by 2 pi / (cf_padding * width of the grid): a larger factor gives a finer
            cf, at the cost of memory.

    Returns:
        PlaceholderDistribution: Distribution with the shape of dist, with all methods and properties set.

    Raises:
        InvalidArgumentError: If an argument is out of its domain.
        UnsupportedOperationError: If dist provides none of pdf, cdf, icdf and cf.
        GridError: If the extent or the pivot of the distribution cannot be computed.
    """
    _check_arguments(n_points, tail_mass, cf_step, min_width, cf_padding)

    available = _available(dist)
    if not available & set(METHODS):
        raise UnsupportedOperationError.of(
            "relax", dist, "at least one of pdf, cdf, icdf, cf is needed"
        )

    result = PlaceholderDistribution(dist.shape).rename(f"Relaxed {dist.name}")
    for method in METHODS:
        if method in available:
            result.set_method(method, getattr(dist, method))
    for prop in PROPERTIES:
        if prop in available:
            result.set_property(prop, getattr(dist, prop))
    if available >= {*METHODS, *PROPERTIES}:
        return result

    shape = dist.shape
    approx = _grid_approximation(
        dist, available, n_points, tail_mass, cf_step, min_width
    )
    if "pdf" not in available:
        result.set_method("pdf", _interpolated(approx.x, approx.f, shape, "pdf"))
    if "cdf" not in available:
        result.set_method("cdf", _interpolated(approx.x, approx.F, shape, "cdf"))
    if "icdf" not in available:
        result.set_method(
            "icdf",
            _interpolated(approx.F, approx.x, shape, "icdf", left_continuous=True),
        )
    if "cf" not in available:
        t, phi = _grid_cf(approx, cf_padding)
        result.set_method("cf", _interpolated(t, phi, shape, "cf"))
    if not available >= set(PROPERTIES):
        moments = dict(zip(PROPERTIES, _grid_moments(approx)))
        for prop in PROPERTIES:
            if prop not in available:
                result.set_property(prop, moments[prop])
    return result
