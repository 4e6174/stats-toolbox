from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox._numpy_engine.checks import broadcast_with_shape, check_shapes
from stats_toolbox._numpy_engine.fourier import sort_frequencies
from stats_toolbox._numpy_engine.integration import normalize_with_antiderivative
from stats_toolbox._numpy_engine.utils import append_unit_axes
from stats_toolbox.convolution.arrays import (
    FourierGrid,
    convolve_cf_values,
    convolve_pdf_values,
    fourier_transform,
    inverse_fourier_transform,
)
from stats_toolbox.distribution.approx import LinearApproxDistribution
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import (
    GridError,
    InvalidArgumentError,
    UnsupportedOperationError,
)
from stats_toolbox.logger import logger
from stats_toolbox.typing import Shape

# Minimal mass of each input distribution on the grid, below which convolve logs a warning
MIN_GRID_MASS = 0.999

# Values of the pdf of the sum below this fraction of its maximum are set to 0: the noise of the FFT would otherwise
# create false mini-plateaus in the tails of the cdf, hence in the icdf
PDF_NOISE_FLOOR = 1e-12


def convolve(
    dists: Sequence[Distribution],
    grid: FourierGrid,
    via: Literal["cf", "pdf"] = "cf",
) -> LinearApproxDistribution:
    """Distribution of the sum of independent variables, approximated on a grid.

    The shapes of the distributions broadcast together: element [i] of the result is the distribution of the sum of
    the elements [i] of the inputs. The result provides pdf, cdf, icdf and cf, interpolated on the grid, hence
    sample, and mean and var when all the inputs provide them.

    The grid must cover the support of the sum, otherwise the mass wraps around from one edge to the other, and its
    step must be small enough for the characteristic functions to vanish at pi / grid.dx. A warning is logged when
    the mass of an input distribution on the grid, computed from its cdf, is below MIN_GRID_MASS.

    Math:
        f_{X+Y} = f_X * f_Y and phi_{X+Y} = phi_X * phi_Y, the pdf being computed by Fourier inversion.
        E[X+Y] = E[X] + E[Y] and Var[X+Y] = Var[X] + Var[Y], exactly.

    Args:
        dists (Sequence[Distribution]): Distributions of the variables to sum, at least one.
        grid (FourierGrid): Grid of the result. Its batch, if any, must be broadcastable to the shape of the result.
        via (Literal["cf", "pdf"]): Inputs of the computation. "cf" evaluates the characteristic functions of the
            distributions, which all need to provide it, and is accurate for discontinuous densities. "pdf"
            evaluates the densities on the grid, and works for any distribution.

    Returns:
        LinearApproxDistribution: Distribution of the sum. The pdf is set to 0 where it is below PDF_NOISE_FLOOR
            times its maximum, and normalized to integrate to 1 on the grid. The cdf is its integral, and the icdf
            its inverse: icdf(0) and icdf(1) are the bounds of the effective support, and flat parts of the cdf
            give jumps of the icdf.
    """
    dists = tuple(dists)
    if len(dists) == 0:
        raise InvalidArgumentError("The convolution needs at least one distribution")
    if via not in ("cf", "pdf"):
        raise InvalidArgumentError(f"via must be 'cf' or 'pdf', got {via!r}")

    shape = broadcast_with_shape(
        [dist.shape for dist in dists],
        [f"distribution {i} ({type(dist).__name__})" for i, dist in enumerate(dists)],
    )
    check_shapes(grid.batch_shape, shape, mode="broadcast_to")
    _warn_low_grid_mass(dists, grid, shape)

    if via == "cf":
        cf_values = _evaluate_on_grid(dists, "cf", grid.t, shape)
        sum_cf = convolve_cf_values(cf_values, axis=1)
        sum_pdf = inverse_fourier_transform(sum_cf, grid).real
    else:
        pdf_values = _evaluate_on_grid(dists, "pdf", grid.x, shape)
        sum_pdf = convolve_pdf_values(pdf_values, grid, axis=1)
        sum_cf = None  # computed from the normalized pdf below

    x = _grid_for_shape(grid.x, shape)
    sum_pdf = np.where(sum_pdf < PDF_NOISE_FLOOR * sum_pdf.max(axis=0), 0.0, sum_pdf)
    try:
        sum_pdf, cdf = normalize_with_antiderivative(sum_pdf, x)
    except GridError as error:
        raise GridError(
            "The density of the sum has no mass on the grid: check that the grid covers its support"
        ) from error
    if sum_cf is None:
        sum_cf = fourier_transform(sum_pdf, grid)

    result = LinearApproxDistribution(shape)
    result.set_method("pdf", x, sum_pdf)
    result.set_method("cdf", x, cdf)
    result.set_method(
        "icdf",
        cdf,
        np.broadcast_to(append_unit_axes(x, cdf.ndim - x.ndim), cdf.shape),
        left_continuous=True,
    )
    # LinearInterpolator needs increasing frequencies: sort them from the FFT ordering
    t = sort_frequencies(_grid_for_shape(grid.t, shape))
    result.set_method("cf", t, sort_frequencies(sum_cf))
    _set_moments(result, dists)
    return result


def _expand_grid_axis(a: NDArray, shape: Shape) -> NDArray:
    """Pad the batch of grid points (n, *batch) with unit axes on the left, to len(shape) batch axes.

    The batch of the grid is then aligned on the right with shape, and axis 0 is never read as a distribution axis.
    The batch is read on the array: grid.t only depends on dx, so it can be smaller than grid.batch_shape.
    """
    batch = a.shape[1:]
    return a.reshape(a.shape[:1] + (1,) * (len(shape) - len(batch)) + batch)


def _grid_for_shape(a: NDArray, shape: Shape) -> NDArray:
    """Grid points for LinearApproxDistribution: (n,) shared when they have no batch, (n, *shape) otherwise."""
    if a.ndim == 1:
        return a
    return np.broadcast_to(_expand_grid_axis(a, shape), (a.shape[0], *shape))


def _evaluate_on_grid(
    dists: tuple[Distribution, ...],
    method: Literal["cf", "pdf", "cdf"],
    points: NDArray,
    shape: Shape,
) -> NDArray:
    """Values of method on the grid points for each distribution, stacked on axis 1. Shape (n, len(dists), *shape).

    The variables are stacked on axis 1 rather than on the last axis, so that the batch of the grid, aligned on the
    right of the values, stays aligned with shape.
    """
    points = _expand_grid_axis(points, shape)
    n = points.shape[0]
    values = []
    for dist in dists:
        try:
            evaluated = getattr(dist, method)(points)
        except UnsupportedOperationError as error:
            hint = {
                "cf": "convolve with via='pdf' instead",
                "pdf": "convolve with via='cf' instead",
            }.get(method, "")
            raise UnsupportedOperationError.of(method, dist, hint) from error
        values.append(np.broadcast_to(evaluated, (n, *shape)))
    return np.stack(values, axis=1)


def _warn_low_grid_mass(
    dists: tuple[Distribution, ...], grid: FourierGrid, shape: Shape
) -> None:
    """Log a warning for each distribution whose mass between the edges of the grid is below MIN_GRID_MASS.

    Distributions without cdf are not checked.
    """
    edges = grid.x[[0, -1]]
    for i, dist in enumerate(dists):
        try:
            cdf_values = _evaluate_on_grid((dist,), "cdf", edges, shape)[:, 0]
        except UnsupportedOperationError:
            continue
        min_mass = np.min(cdf_values[1] - cdf_values[0])
        if min_mass < MIN_GRID_MASS:
            logger.warning(
                f"Distribution {i} ({dist}) has a mass of {min_mass:.3g} on the convolution grid, "
                f"below {MIN_GRID_MASS}: consider expanding the grid to cover its support"
            )


def _set_moments(
    result: LinearApproxDistribution, dists: tuple[Distribution, ...]
) -> None:
    """Set mean and var of the sum as the sums of the moments, when all the distributions provide them."""
    for prop in ("mean", "var"):
        try:
            value = sum(np.asarray(getattr(dist, prop)) for dist in dists)
        except UnsupportedOperationError:
            continue
        result.set_property(prop, value)
