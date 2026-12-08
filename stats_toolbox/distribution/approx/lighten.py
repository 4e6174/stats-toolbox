"""Lightening of a distribution: it is evaluated once on a grid, and only the interpolated grids are kept."""

from stats_toolbox.distribution.approx._grid import (
    METHODS,
    PROPERTIES,
    _available,
    _check_arguments,
    _grid_approximation,
    _grid_cf,
    _grid_moments,
)
from stats_toolbox.distribution.approx.linear_approx import LinearApproxDistribution
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.errors import UnsupportedOperationError


def lighten(
    dist: Distribution,
    *,
    n_points: int = 2**10,
    tail_mass: float = 1e-6,
    cf_step: float = 1e-3,
    min_width: float = 1e-6,
    cf_padding: int = 16,
) -> LinearApproxDistribution:
    """Lighten a distribution into a piecewise linear approximation of itself, whose calls cost an interpolation
    whatever the cost of dist.

    Every method is replaced by its interpolation on a regular grid covering all but tail_mass of the distribution,
    as in relax, even those that dist provides: nothing is delegated to dist afterwards. The cf is rebuilt from the
    pdf, so an atom of dist becomes a narrow peak. The result is a snapshot: a later change of dist is not followed.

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
        LinearApproxDistribution: Distribution with the shape of dist, with all methods and properties set. Its mean
            and var are those of dist when it provides them, else computed on the grid.

    Raises:
        InvalidArgumentError: If an argument is out of its domain.
        UnsupportedOperationError: If dist provides none of pdf, cdf, icdf and cf.
        GridError: If the extent or the pivot of the distribution cannot be computed.
    """
    _check_arguments(n_points, tail_mass, cf_step, min_width, cf_padding)

    available = _available(dist)
    if not available & set(METHODS):
        raise UnsupportedOperationError.of(
            "lighten", dist, "at least one of pdf, cdf, icdf, cf is needed"
        )

    approx = _grid_approximation(
        dist, available, n_points, tail_mass, cf_step, min_width
    )
    result = LinearApproxDistribution(dist.shape).rename(f"Light {dist.name}")
    result.set_method("pdf", approx.x, approx.f)
    result.set_method("cdf", approx.x, approx.F)
    result.set_method("icdf", approx.F, approx.x, left_continuous=True)
    result.set_method("cf", *_grid_cf(approx, cf_padding))
    moments = dict(zip(PROPERTIES, _grid_moments(approx)))
    for prop in PROPERTIES:
        result.set_property(
            prop, getattr(dist, prop) if prop in available else moments[prop]
        )
    return result
