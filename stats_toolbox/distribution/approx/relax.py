"""Completion of a distribution: the methods and properties it does not provide are approximated on a grid."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri

from stats_toolbox._numpy_engine.fourier import (
    FourierGrid,
    fourier_transform,
    inverse_fourier_transform,
    sort_frequencies,
)
from stats_toolbox._numpy_engine.integration import (
    cumulative_trapezoid,
    normalize_with_antiderivative,
    trapezoid_values,
)
from stats_toolbox._numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.distribution.core import Distribution, as_grid_points
from stats_toolbox.distribution.special import PlaceholderDistribution
from stats_toolbox.errors import (
    GridError,
    InvalidArgumentError,
    UnsupportedOperationError,
)
from stats_toolbox.typing import Shape

METHODS = ("pdf", "cdf", "icdf", "cf")
PROPERTIES = ("mean", "var")
PROBES = {
    "pdf": 0.0,
    "cdf": 0.0,
    "icdf": 0.5,
    "cf": 0.0,
}  # point d'appel pour sonder une méthode
MAX_DOUBLINGS = 60  # windows [-2^k, 2^k], k = 0..60
BISECTION_STEPS = 60  # iterations of the bisection tightening the extent
MASS_TOL = 1e-3  # tolerated gap to 1 of the mass of the pdf on the final grid
OUTSIDE = {  # behavior outside the grid, same as LinearApproxDistribution
    "pdf": {"outside": "fill", "fill_value": 0},
    "cdf": {"outside": "extrapolate"},
    "icdf": {"outside": "extrapolate"},
    "cf": {"outside": "fill", "fill_value": 0},
}


def _check_arguments(
    n_points: int,
    tail_mass: float,
    cf_step: float,
    min_width: float,
    cf_padding: int,
) -> None:
    """Raise InvalidArgumentError if an argument of relax is out of its domain."""
    if n_points < 2:
        raise InvalidArgumentError(f"n_points must be at least 2, got {n_points}")
    if not 0 < tail_mass < 1:
        raise InvalidArgumentError(f"tail_mass must be in (0, 1), got {tail_mass}")
    if not cf_step > 0:
        raise InvalidArgumentError(f"cf_step must be strictly positive, got {cf_step}")
    if cf_padding < 1:
        raise InvalidArgumentError(f"cf_padding must be at least 1, got {cf_padding}")
    if not min_width > 0:
        raise InvalidArgumentError(
            f"min_width must be strictly positive, got {min_width}"
        )


def _available(dist: Distribution) -> set[str]:
    """Names of the methods and properties that dist provides."""
    available = set()
    for name in (*METHODS, *PROPERTIES):
        try:
            if name in PROPERTIES:
                getattr(dist, name)
            else:
                getattr(dist, name)(PROBES[name])
        except UnsupportedOperationError:
            continue
        available.add(name)
    return available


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


def _derivative(F: NDArray, dx: NDArray) -> NDArray:
    """Finite difference of F along axis 0, for a grid of step dx."""
    return np.gradient(F, axis=0) / dx


def _unit_mass(f: NDArray, x: NDArray, name: str) -> NDArray:
    """Density f divided by its trapezoidal integral, so that its interpolation integrates to 1."""
    mass = cumulative_trapezoid(f, x)[-1]
    if not np.all(mass > 0):
        raise GridError(f"The pdf of {name} has no positive mass on the grid")
    return f / mass


# Extent of the distribution: each function returns (lo, hi) of shape `shape`


def _extent_icdf(dist: Distribution, eps: float) -> tuple[NDArray, NDArray]:
    """Extent from the quantiles of levels eps and 1 - eps."""
    return np.asarray(dist.icdf(eps)), np.asarray(dist.icdf(1 - eps))


def _extent_moments(
    mean: NDArray, var: NDArray, n_std: float
) -> tuple[NDArray, NDArray]:
    """Extent of n_std standard deviations on each side of the mean."""
    spread = n_std * np.sqrt(var)
    return mean - spread, mean + spread


def _extent_cdf(dist: Distribution, eps: float) -> tuple[NDArray, NDArray]:
    """Extent found by doubling a window then bisection, where the cdf crosses eps and 1 - eps."""
    r = 2.0 ** np.arange(MAX_DOUBLINGS + 1)
    f_lo = dist.cdf(as_grid_points(-r, dist))
    f_hi = dist.cdf(as_grid_points(r, dist))
    reached_lo = f_lo <= eps
    reached_hi = f_hi >= 1 - eps
    if not (reached_lo.any(axis=0).all() and reached_hi.any(axis=0).all()):
        raise GridError(
            f"The cdf of {dist.name} does not reach {eps} / {1 - eps} within "
            f"[-2^{MAX_DOUBLINGS}, 2^{MAX_DOUBLINGS}]: check that it tends to 0 and 1"
        )
    lo0 = -r[reached_lo.argmax(axis=0)]
    hi0 = r[reached_hi.argmax(axis=0)]

    # Lower bound: invariant F(a) <= eps < F(b)
    a, b = lo0, hi0
    for _ in range(BISECTION_STEPS):
        m = (a + b) / 2
        below = np.asarray(dist.cdf(m)) <= eps
        a, b = np.where(below, m, a), np.where(below, b, m)
    lo = a

    # Upper bound: invariant F(a) < 1 - eps <= F(b)
    a, b = lo0, hi0
    for _ in range(BISECTION_STEPS):
        m = (a + b) / 2
        above = np.asarray(dist.cdf(m)) >= 1 - eps
        a, b = np.where(above, a, m), np.where(above, m, b)
    hi = b
    return lo, hi


def _extent_cf(
    dist: Distribution, n_std: float, cf_step: float
) -> tuple[NDArray, NDArray]:
    """Extent from the mean and variance estimated by finite differences of the cf at 0."""
    h = cf_step
    phi = dist.cf(as_grid_points(np.array([h, -h]), dist))
    mean = (phi[0] - phi[1]).imag / (2 * h)
    m2 = (2 - phi[0] - phi[1]).real / h**2
    var = np.maximum(m2 - mean**2, 0)
    return _extent_moments(mean, var, n_std)


def _extent_pdf(
    dist: Distribution, n_points: int, tail_mass: float
) -> tuple[NDArray, NDArray]:
    """Extent found by doubling a window until it holds the mass of the pdf, then cutting its tails."""
    shape = dist.shape
    x_found = np.zeros((n_points, *shape))
    f_found = np.zeros((n_points, *shape))
    found = np.zeros(shape, dtype=bool)
    best_mass = np.full(shape, -np.inf)

    for k in range(MAX_DOUBLINGS + 1):
        x = np.linspace(-(2.0**k), 2.0**k, n_points)
        f = np.asarray(dist.pdf(as_grid_points(x, dist)))
        mass = cumulative_trapezoid(f, x)[-1]
        best_mass = np.fmax(best_mass, mass)
        selected = (mass >= 1 - tail_mass) & ~found
        x_found = np.where(selected, as_grid_points(x, dist), x_found)
        f_found = np.where(selected, f, f_found)
        found |= selected
        if found.all():
            break

    if not found.all():
        raise GridError(
            f"The pdf of {dist.name} has a mass of {best_mass[~found].max():.3g} at most within "
            f"[-2^{MAX_DOUBLINGS}, 2^{MAX_DOUBLINGS}]: it may be too narrow for the grid "
            "(increase n_points), or not integrate to 1. "
            "Providing icdf or cdf avoids this search"
        )

    # Tightening on the selected window
    C = cumulative_trapezoid(f_found, x_found)
    C = C / C[-1]
    last_lo = n_points - 1 - np.argmax((C <= tail_mass / 2)[::-1], axis=0)
    first_hi = np.argmax(C >= 1 - tail_mass / 2, axis=0)
    lo = np.take_along_axis(x_found, last_lo[None], axis=0)[0]
    hi = np.take_along_axis(x_found, first_hi[None], axis=0)[0]
    return lo, hi


def _extent(
    dist: Distribution,
    available: set[str],
    n_points: int,
    tail_mass: float,
    cf_step: float,
    min_width: float,
) -> tuple[NDArray, NDArray, NDArray]:
    """Interval holding all but tail_mass of the distribution, and mask of the elements of (almost) zero width."""
    eps = tail_mass / 2
    n_std = float(ndtri(1 - eps))
    # From the most faithful source to the roughest: quantiles, then the cdf and the pdf searched on the real
    # distribution, then the moments, which describe its tails as a normal law would, and the cf, from which the
    # moments are estimated
    if "icdf" in available:
        source = "icdf"
        lo, hi = _extent_icdf(dist, eps)
    elif "cdf" in available:
        source = "cdf"
        lo, hi = _extent_cdf(dist, eps)
    elif "pdf" in available:
        source = "pdf"
        lo, hi = _extent_pdf(dist, n_points, tail_mass)
    elif {"mean", "var"} <= available:
        source = "mean and var"
        lo, hi = _extent_moments(dist.mean, dist.var, n_std)
    else:
        source = "cf"
        lo, hi = _extent_cf(dist, n_std, cf_step)

    lo = np.broadcast_to(np.asarray(lo, dtype=np.float64), dist.shape)
    hi = np.broadcast_to(np.asarray(hi, dtype=np.float64), dist.shape)
    if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
        raise GridError(
            f"The extent of {dist.name} is not finite for some element: "
            f"decrease tail_mass, or check its {source}"
        )

    # An atom at the lower end of the extent (a distribution censored below) must lie inside the grid: its cdf is 0
    # just before it. With an icdf, lo is exactly the atom, where the cdf already holds its mass
    lo = np.nextafter(lo, -np.inf)

    c = (lo + hi) / 2
    delta = np.maximum(1, np.abs(c)) * min_width
    degenerate = hi - lo < delta
    lo, hi = np.where(degenerate, c - delta, lo), np.where(degenerate, c + delta, hi)
    return lo, hi, degenerate


def _normalized_cdf(F: NDArray, name: str) -> NDArray:
    """Cdf values rescaled to go from 0 to 1 on the grid, GridError if constant."""
    width = F[-1] - F[0]
    if not np.all(width > 0):
        raise GridError(f"The cdf of {name} is constant on the grid")
    return (F - F[0]) / width


def _check_cdf_ends(F: NDArray, name: str) -> None:
    """GridError if the cdf does not go from about 0 to about 1 on the grid: the mass outside would be lost by the
    rescaling of the cdf."""
    if not (np.all(F[0] <= MASS_TOL) and np.all(F[-1] >= 1 - MASS_TOL)):
        raise GridError(
            f"The cdf of {name} goes from {F[0].min():.3g} to {F[-1].min():.3g} on the final grid, "
            "instead of from 0 to 1: the extent is wrong or a jump of the cdf is missed at its end"
        )


def _pivot(
    dist: Distribution,
    available: set[str],
    x: NDArray,
    dx: NDArray,
    degenerate: NDArray,
    eps: float,
) -> tuple[NDArray, NDArray]:
    """Cdf F and pdf f on the regular grid x of step dx, from the first source available."""
    n_points = x.shape[0]
    if "cdf" in available:
        F_raw = np.asarray(dist.cdf(x))
        _check_cdf_ends(F_raw, dist.name)
        F = _normalized_cdf(F_raw, dist.name)
        if "pdf" in available:
            f = np.asarray(dist.pdf(x))
        else:
            f = _derivative(F, dx)
        f = _unit_mass(f, x, dist.name)
    elif "pdf" in available:
        f_raw = np.asarray(dist.pdf(x))
        mass = cumulative_trapezoid(f_raw, x)[-1]
        if not np.all(np.abs(mass - 1) <= MASS_TOL):
            worst = mass.flat[np.argmax(np.abs(mass - 1))]
            raise GridError(
                f"The pdf of {dist.name} has a mass of {worst:.3g} on the final grid: "
                "a narrow peak is probably undersampled, increase n_points"
            )
        f, F = normalize_with_antiderivative(f_raw, x)
    elif "icdf" in available:
        p = np.linspace(eps, 1 - eps, n_points)
        x_p = np.asarray(dist.icdf(as_grid_points(p, dist)))
        x_p = np.where(degenerate, x, x_p)
        p_b = np.broadcast_to(as_grid_points(p, dist), x_p.shape)
        F = LinearInterpolator(x_p, p_b, left_continuous=True)(x, outside="clip")
        F = _normalized_cdf(F, dist.name)
        f = _unit_mass(_derivative(F, dx), x, dist.name)
    else:  # cf
        grid = FourierGrid(x0=x[0], dx=dx, n=n_points)
        f_raw = np.clip(
            inverse_fourier_transform(np.asarray(dist.cf(grid.t)), grid).real, 0, None
        )
        f, F = normalize_with_antiderivative(f_raw, x)
    return F, f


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
    eps = tail_mass / 2
    lo, hi, degenerate = _extent(
        dist, available, n_points, tail_mass, cf_step, min_width
    )

    dx = (hi - lo) / (n_points - 1)
    k = np.arange(n_points).reshape((n_points,) + (1,) * len(shape))
    # Regular grid, shape (n_points, *shape). The last point is set to hi: lo + dx * (n_points - 1) can fall just
    # below it by rounding, and miss an atom at hi (a distribution censored above)
    x = np.where(k == n_points - 1, hi, lo + dx * k)

    F, f = _pivot(dist, available, x, dx, degenerate, eps)

    if "pdf" not in available:
        result.set_method("pdf", _interpolated(x, f, shape, "pdf"))
    if "cdf" not in available:
        result.set_method("cdf", _interpolated(x, F, shape, "cdf"))
    if "icdf" not in available:
        result.set_method(
            "icdf", _interpolated(F, x, shape, "icdf", left_continuous=True)
        )
    if "cf" not in available:
        # Zero-padding refines the frequency grid: its step is 2 pi / (n_padded * dx)
        n_padded = n_points * cf_padding
        padded_grid = FourierGrid(x0=lo, dx=dx, n=n_padded)
        # The end points count for half, as in the trapezoidal rule that normalizes f: a peak on an end point of the
        # grid (an atom at a bound) must not weigh more in the cf than in the cdf
        f_padded = np.concatenate(
            [trapezoid_values(f), np.zeros((n_padded - n_points, *shape))], axis=0
        )
        phi = fourier_transform(f_padded, padded_grid)
        t = np.broadcast_to(padded_grid.t, (n_padded, *shape))
        result.set_method(
            "cf",
            _interpolated(sort_frequencies(t), sort_frequencies(phi), shape, "cf"),
        )

    if "mean" not in available or "var" not in available:
        mean = hi - cumulative_trapezoid(F, x)[-1]
        if "mean" not in available:
            result.set_property("mean", mean)
        if "var" not in available:
            second = hi**2 - 2 * cumulative_trapezoid(x * F, x)[-1]
            result.set_property("var", np.maximum(second - mean**2, 0))
    return result
