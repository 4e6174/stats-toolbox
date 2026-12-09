"""Catalog of the distributions shared by the tests.

See docs/tests.md for the organization of the tests and the guide for additions.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pytest

from stats_toolbox.convolution import FourierGrid, auto_grid, convolve
from stats_toolbox.distribution import (
    Beta,
    Dirac,
    Distribution,
    Exponential,
    Gamma,
    KDEDistribution,
    LinearApproxDistribution,
    LogLogistic,
    LogNormal,
    Normal,
    PlaceholderDistribution,
    Uniform,
    lighten,
    relax,
)
from stats_toolbox.transforms import (
    AffineTransformationDistribution,
    Bounds,
    CensoredDistribution,
    MixtureDistribution,
    TruncatedDistribution,
)

SHAPES = [(), (3,), (3, 4)]
ALL_METHODS = ("pdf", "cdf", "icdf", "cf")

# Parameters with a leading axis of points, which is not part of the distribution shape
LEADING_AXIS_PARAMS = {"samples"}


@dataclass
class Precision:
    """Tolerances of the global consistency tests, to relax for approximated distributions"""

    # Numerical integrals of the pdf: total mass, moments, cf
    integral_atol: float = 1e-3
    # Finite difference of the cdf against the pdf
    derivative_atol: float = 1e-6
    # cdf(icdf(p)) against p
    cdf_of_icdf_atol: float = 1e-12
    # icdf(cdf(x)) against x
    icdf_of_cdf_atol: float = 1e-10
    # cf(0) against 1, exact by default
    cf_at_zero_atol: float = 0.0
    # |cf| against 1, added to 1e-12
    cf_modulus_atol: float = 0.0
    # Moments of a large sample against mean and var, added to the 5 standard errors: bias of approximated moments
    sample_moments_atol: float = 0.0
    # Probabilities at which the icdf is tested, narrower when the tails are coarsely approximated
    p_range: tuple[float, float] = (0.001, 0.999)


@dataclass
class Case:
    name: str
    factory: Callable[[dict], Distribution]
    make_params: Callable[[np.random.Generator, tuple], dict]
    methods: tuple[str, ...]  # provided among ALL_METHODS
    moments: bool  # whether mean and var are provided
    random: bool = True  # False for a point mass: its samples never vary
    shapes: list[tuple] = field(default_factory=lambda: SHAPES)
    # Global consistency tests: [lower, upper] of the support, infinite bounds when unbounded, and interval
    # holding all the mass up to ~1e-12 for the parameters used. No mass: the case is not tested on them
    support: tuple[float, float] = (-np.inf, np.inf)
    mass: tuple[float, float] | None = None
    precision: Precision = field(default_factory=Precision)


def normal_params(rng, shape):
    """mean ~ N(0, 1), std in [0.5, 1.5]"""
    return {
        "mean": np.asarray(rng.normal(size=shape)),
        "std": np.asarray(rng.uniform(0.5, 1.5, size=shape)),
    }


def bounds_params(rng, shape):
    return {
        "lower": np.asarray(rng.uniform(-2, 0, size=shape)),
        "upper": np.asarray(rng.uniform(0.5, 3, size=shape)),
    }


def affine_params(rng, shape):
    return {
        "loc": np.asarray(rng.uniform(-2, 2, size=shape)),
        "scale": np.asarray(
            rng.choice([-1.0, 1.0], size=shape) * rng.uniform(0.5, 1.5, size=shape)
        ),
    }


def relaxed_normal_cdf(params: dict) -> Distribution:
    """Normal known only by its cdf, relaxed by relax: every other method and moment is approximated"""
    normal = Normal(params["mean"], params["std"])
    placeholder = PlaceholderDistribution(normal.shape)
    placeholder.set_method("cdf", normal.cdf)
    return relax(placeholder)


def linear_approx(params: dict, per_element_grid: bool) -> LinearApproxDistribution:
    """Discretization of a Normal distribution, on grids shared by all elements or on grids per element"""
    normal = Normal(params["mean"], params["std"])
    shape = normal.shape
    points = (-1, *(1,) * len(shape))  # grid on a leading axis
    p = np.linspace(0.001, 0.999, 201)
    t = np.arange(-200, 201) * 0.05  # holds t = 0 exactly
    if per_element_grid:
        # Grids of shape (n_grid, *shape), x adapted to each element
        x = normal.mean + np.sqrt(normal.var) * np.linspace(-8, 8, 201).reshape(points)
        p = np.broadcast_to(p.reshape(points), (p.size, *shape))
        t = np.broadcast_to(t.reshape(points), (t.size, *shape))
    else:
        # Grids of shape (n_grid,), shared by all the elements
        x = np.linspace(-15, 15, 401)

    def on_points(grid):
        """Grid broadcast against the distribution, on a leading axis"""
        return grid.reshape(points) if grid.ndim == 1 else grid

    dist = LinearApproxDistribution(shape)
    dist.set_method("pdf", x, normal.pdf(on_points(x)))
    dist.set_method("cdf", x, normal.cdf(on_points(x)))
    dist.set_method("icdf", p, normal.icdf(on_points(p)))
    dist.set_method("cf", t, normal.cf(on_points(t)))
    dist.set_property("mean", params["mean"])
    dist.set_property("var", params["std"] ** 2)
    return dist


CASES = [
    Case(
        name="normal",
        factory=lambda p: Normal(p["mean"], p["std"]),
        make_params=normal_params,
        methods=ALL_METHODS,
        moments=True,
        mass=(-15.0, 15.0),
    ),
    Case(
        name="exponential",
        factory=lambda p: Exponential(p["mean"]),
        make_params=lambda rng, shape: {
            "mean": np.asarray(rng.uniform(0.5, 2, size=shape))
        },
        methods=ALL_METHODS,
        moments=True,
        support=(0.0, np.inf),
        mass=(0.0, 60.0),
    ),
    Case(
        name="uniform",
        factory=lambda p: Uniform(),
        make_params=lambda rng, shape: {},
        methods=ALL_METHODS,
        moments=True,
        shapes=[()],
        support=(0.0, 1.0),
        mass=(0.0, 1.0),
    ),
    # Point mass: no pdf, the global consistency properties are tried on it
    Case(
        name="dirac",
        factory=lambda p: Dirac(),
        make_params=lambda rng, shape: {},
        methods=("cdf", "icdf", "cf"),
        moments=True,
        random=False,
        shapes=[()],
        support=(0.0, 0.0),
        mass=(0.0, 0.0),
    ),
    # Batch of point masses: atoms at random locations
    Case(
        name="affine_dirac",
        factory=lambda p: AffineTransformationDistribution(
            Dirac(), loc=p["loc"], scale=1.0
        ),
        make_params=lambda rng, shape: {
            "loc": np.asarray(rng.uniform(-2, 2, size=shape))
        },
        methods=("cdf", "icdf", "cf"),
        moments=True,
        random=False,
    ),
    # The mass beyond 100 is ~5e-17 in the worst case alpha = 5, theta = 2
    Case(
        name="gamma",
        factory=lambda p: Gamma(p["alpha"], p["theta"]),
        make_params=lambda rng, shape: {
            "alpha": np.asarray(rng.uniform(2, 5, size=shape)),
            "theta": np.asarray(rng.uniform(0.5, 2, size=shape)),
        },
        methods=ALL_METHODS,
        moments=True,
        support=(0.0, np.inf),
        mass=(0.0, 100.0),
    ),
    Case(
        name="beta",
        factory=lambda p: Beta(p["alpha"], p["beta"]),
        make_params=lambda rng, shape: {
            "alpha": np.asarray(rng.uniform(2, 5, size=shape)),
            "beta": np.asarray(rng.uniform(2, 5, size=shape)),
        },
        methods=("pdf", "cdf", "icdf"),
        moments=True,
        support=(0.0, 1.0),
        mass=(0.0, 1.0),
    ),
    # mu in [-0.5, 0.5], sigma in [0.2, 0.5]: the mass beyond 100 is below 1e-15. The kurtosis stays below 9, as the
    # sampling tests need
    Case(
        name="lognormal",
        factory=lambda p: LogNormal(p["mu"], p["sigma"]),
        make_params=lambda rng, shape: {
            "mu": np.asarray(rng.uniform(-0.5, 0.5, size=shape)),
            "sigma": np.asarray(rng.uniform(0.2, 0.5, size=shape)),
        },
        methods=("pdf", "cdf", "icdf"),
        moments=True,
        support=(0.0, np.inf),
        mass=(0.0, 100.0),
    ),
    # beta in [8, 12]: the kurtosis stays below 9, as the sampling tests need (it is infinite for beta <= 4). The mass
    # beyond 100 is below 3e-14 in the worst case alpha = 2, beta = 8
    Case(
        name="loglogistic",
        factory=lambda p: LogLogistic(p["alpha"], p["beta"]),
        make_params=lambda rng, shape: {
            "alpha": np.asarray(rng.uniform(0.5, 2, size=shape)),
            "beta": np.asarray(rng.uniform(8, 12, size=shape)),
        },
        methods=("pdf", "cdf", "icdf"),
        moments=True,
        support=(0.0, np.inf),
        mass=(0.0, 100.0),
    ),
    Case(
        name="kde",
        factory=lambda p: KDEDistribution(p["samples"], p["kernel_std"]),
        make_params=lambda rng, shape: {
            "samples": rng.normal(size=(50, *shape)),
            "kernel_std": np.asarray(rng.uniform(0.3, 0.8, size=shape)),
        },
        methods=("pdf", "cdf", "cf"),
        moments=True,
        mass=(-15.0, 15.0),
    ),
    # KDE on a grid by binning + FFT. Shape () only: the number of points is common to a batch, and depends on its
    # bandwidths and samples, so the grids differ from the isolated elements (batches are tested against the exact
    # KDE in test_fit_computations.py)
    Case(
        name="kde_fast_estimate",
        factory=lambda p: KDEDistribution(
            p["samples"], p["kernel_std"]
        ).fast_estimate(),
        make_params=lambda rng, shape: {
            "samples": rng.normal(size=(50, *shape)),
            "kernel_std": np.asarray(rng.uniform(0.3, 0.8, size=shape)),
        },
        methods=ALL_METHODS,
        moments=True,
        shapes=[()],
        mass=(-15.0, 15.0),
        # Measured: 4.7e-3 on the derivative of the cdf (staircase), 1.3e-3 on the variance from the integral of the
        # pdf, 1.1e-16 on cf(0) (rounding of the FFT)
        precision=Precision(
            derivative_atol=1e-2, integral_atol=3e-3, cf_at_zero_atol=1e-15
        ),
    ),
    # The derivative of the piecewise linear cdf is a staircase. The icdf grid is coarse in the tails: icdf is
    # tested on [0.01, 0.99], with errors ~6e-4 on p, amplified up to ~1.3e-2 on x by the slope of icdf
    Case(
        name="linear_shared_grid",
        factory=lambda p: linear_approx(p, per_element_grid=False),
        make_params=normal_params,
        methods=ALL_METHODS,
        moments=True,
        mass=(-15.0, 15.0),
        precision=Precision(
            derivative_atol=3e-2,
            cdf_of_icdf_atol=1e-3,
            icdf_of_cdf_atol=2e-2,
            p_range=(0.01, 0.99),
        ),
    ),
    # Same, and the grid step up to 0.12 for std 1.5 biases the variance of the interpolated pdf by ~2e-3
    Case(
        name="linear_per_element_grid",
        factory=lambda p: linear_approx(p, per_element_grid=True),
        make_params=normal_params,
        methods=ALL_METHODS,
        moments=True,
        mass=(-15.0, 15.0),
        precision=Precision(
            integral_atol=5e-3,
            derivative_atol=3e-2,
            cdf_of_icdf_atol=1e-3,
            icdf_of_cdf_atol=2e-2,
            p_range=(0.01, 0.99),
        ),
    ),
    # Sum of a Normal and an Exponential, on the grid of auto_grid: dx ~ 0.55 for std 1, chosen so that the
    # characteristic functions vanish at the Nyquist frequency, not to interpolate the pdf accurately. The linear
    # interpolation between the nodes gives, measured: 0.08 on the derivative of the cdf (staircase), 0.08 on the
    # integrals of the pdf (moments, cf), 0.011 on the empirical moments. Shape () only: auto_grid takes a common n
    # for a batch, larger than the one of an element on its own, so the grids differ from the isolated elements
    # (batches of convolve are tested in test_convolution_interface.py)
    Case(
        name="convolved_auto_grid",
        factory=lambda p: convolve(
            dists := [Normal(p["mean"], p["std"]), Exponential(1.0)], auto_grid(dists)
        ),
        make_params=normal_params,
        methods=ALL_METHODS,
        moments=True,
        shapes=[()],
        mass=(-15.0, 40.0),
        precision=Precision(
            integral_atol=1e-1,
            derivative_atol=1e-1,
            sample_moments_atol=2e-2,
        ),
    ),
    # Same sum, on a manual grid fine enough for the interpolation (dx = 0.02), shared by all the elements, so that
    # the batched elements match the ones built on their own
    Case(
        name="convolved_fine_grid",
        factory=lambda p: convolve(
            [Normal(p["mean"], p["std"]), Exponential(1.0)],
            FourierGrid(-20.0, 0.02, 4096),
        ),
        make_params=normal_params,
        methods=ALL_METHODS,
        moments=True,
        mass=(-15.0, 40.0),
        # Measured: 3.4e-3 on the derivative of the cdf (staircase), 1.5e-3 on the cf from the integral of the pdf
        precision=Precision(derivative_atol=1e-2, integral_atol=3e-3),
    ),
    # Normal known only by its cdf: pdf, icdf, cf, mean and var come from relax
    Case(
        name="relaxed_normal_cdf",
        factory=relaxed_normal_cdf,
        make_params=normal_params,
        methods=ALL_METHODS,
        moments=True,
        mass=(-15.0, 15.0),
        # Measured on 1024 points: 1.9e-5 on the derivative of the cdf (staircase), 2.5e-6 on cdf(icdf(p)), 1.7e-4 on
        # icdf(cdf(x)) on [0.001, 0.999] (slope of the icdf in the tails), 2.5e-8 on cf(0) and |cf|: the FFT sums
        # the pdf by the rectangle rule, and the pdf is normalized by the trapezoidal rule
        precision=Precision(
            derivative_atol=3e-5,
            cdf_of_icdf_atol=5e-6,
            icdf_of_cdf_atol=3e-4,
            cf_at_zero_atol=1e-7,
            cf_modulus_atol=1e-7,
        ),
    ),
    # Lightened truncated Gamma mixture: every method and moment is an interpolation on a grid (a censored one has an
    # atom, which the derivative of the cdf cannot test)
    Case(
        name="lightened_truncated_gamma_mixture",
        factory=lambda p: lighten(
            TruncatedDistribution(
                MixtureDistribution(
                    [Gamma(p["alpha"], p["theta"]), Gamma(2.0, 3.0)], [1.0, 0.5]
                ),
                Bounds(upper=20.0),
            )
        ),
        make_params=lambda rng, shape: {
            "alpha": np.asarray(rng.uniform(2, 5, size=shape)),
            "theta": np.asarray(rng.uniform(0.5, 2, size=shape)),
        },
        methods=ALL_METHODS,
        moments=True,
        support=(0.0, 20.0),
        mass=(0.0, 20.0),
        # Measured: 9.2e-3 on the derivative of the cdf (staircase), 1.2e-3 on the cf from the integral of the pdf,
        # 1.8e-15 on cf(0) (rounding of the FFT)
        precision=Precision(
            derivative_atol=2e-2, integral_atol=3e-3, cf_at_zero_atol=5e-15
        ),
    ),
    Case(
        name="truncated_normal",
        factory=lambda p: TruncatedDistribution(
            Normal(p["mean"], p["std"]), Bounds(-1.0, 2.0)
        ),
        make_params=normal_params,
        methods=("pdf", "cdf", "icdf"),
        moments=False,
        support=(-1.0, 2.0),
        mass=(-1.0, 2.0),
    ),
    # Atoms at the bounds, no pdf
    Case(
        name="censored_normal",
        factory=lambda p: CensoredDistribution(
            Normal(p["mean"], p["std"]), Bounds(-1.0, 1.0)
        ),
        make_params=normal_params,
        methods=("cdf", "icdf"),
        moments=False,
        support=(-1.0, 1.0),
        mass=(-1.0, 1.0),
    ),
    # Shapes and broadcasting only, below
    Case(
        name="truncated_linear",
        factory=lambda p: TruncatedDistribution(
            linear_approx(p, per_element_grid=False), Bounds(-1.0, 2.0)
        ),
        make_params=normal_params,
        methods=("pdf", "cdf", "icdf"),
        moments=False,
    ),
    # Bounds enlarge a scalar baseline to the shape of the distribution
    Case(
        name="truncated_enlarged",
        factory=lambda p: TruncatedDistribution(
            Normal(0.5, 1.2), Bounds(p["lower"], p["upper"])
        ),
        make_params=bounds_params,
        methods=("pdf", "cdf", "icdf"),
        moments=False,
    ),
    Case(
        name="censored_enlarged",
        factory=lambda p: CensoredDistribution(
            Normal(0.5, 1.2), Bounds(p["lower"], p["upper"])
        ),
        make_params=bounds_params,
        methods=("cdf", "icdf"),
        moments=False,
    ),
    Case(
        name="affine_gamma",
        factory=lambda p: AffineTransformationDistribution(
            Gamma(3.0, 1.0), p["loc"], p["scale"]
        ),
        make_params=affine_params,
        methods=ALL_METHODS,
        moments=True,
        mass=(-60.0, 60.0),
    ),
    Case(
        name="normal_mixture",
        factory=lambda p: MixtureDistribution(
            [Normal(p["mean"], p["std"]), Normal(-2.0, 0.8), Normal(3.0, 0.5)],
            [1.0, p["weight"], 0.5],
        ),
        make_params=lambda rng, shape: {
            **normal_params(rng, shape),
            "weight": np.asarray(rng.uniform(0.2, 2, size=shape)),
        },
        methods=("pdf", "cdf", "cf"),
        moments=True,
        mass=(-15.0, 15.0),
        precision=Precision(cf_at_zero_atol=1e-15),
    ),
    Case(
        name="normal_mixture_enlarged",
        factory=lambda p: MixtureDistribution(
            [Normal(-2.0, 0.8), Normal(0.5, 1.2), Normal(3.0, 0.5)],
            [p["weight_0"], p["weight_1"], 1.0],
        ),
        make_params=lambda rng, shape: {
            "weight_0": np.asarray(rng.uniform(0.2, 2, size=shape)),
            "weight_1": np.asarray(rng.uniform(0.2, 2, size=shape)),
        },
        methods=("pdf", "cdf", "cf"),
        moments=True,
        mass=(-15.0, 15.0),
        precision=Precision(cf_at_zero_atol=1e-15),
    ),
]


def element_params(params: dict, idx: tuple) -> dict:
    """Parameters of the element idx of the distribution"""
    return {
        name: value[(slice(None), *idx)] if name in LEADING_AXIS_PARAMS else value[idx]
        for name, value in params.items()
    }


@dataclass
class Built:
    case: Case
    shape: tuple
    params: dict
    dist: Distribution

    def element(self, idx: tuple) -> Distribution:
        return self.case.factory(element_params(self.params, idx))


@pytest.fixture(
    params=[(case, shape) for case in CASES for shape in case.shapes],
    ids=lambda param: f"{param[0].name}-shape{param[1]}",
)
def built(request) -> Built:
    case, shape = request.param
    params = case.make_params(np.random.default_rng(0), shape)
    dist = case.factory(params)
    assert dist.shape == shape
    return Built(case, shape, params, dist)


X_KINDS = ["scalar", "one", "shape", "n+shape", "n+ones", "k+n+ones", "one+shape"]


def x_shape_of(kind: str, shape: tuple) -> tuple:
    """Shapes of x evaluated on a distribution of shape `shape`, from the kinds of X_KINDS"""
    ones = (1,) * len(shape)
    return {
        "scalar": (),
        "one": (1,),
        "shape": shape,
        "n+shape": (5, *shape),
        "n+ones": (5, *ones),
        "k+n+ones": (2, 5, *ones),
        "one+shape": (1, *shape),
    }[kind]


def make_input(method: str, x_shape: tuple, rng: np.random.Generator) -> np.ndarray:
    if method == "icdf":
        return rng.uniform(0.05, 0.95, size=x_shape)
    return 2 * rng.normal(size=x_shape)
