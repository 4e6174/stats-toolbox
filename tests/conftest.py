"""Distributions of shapes (), (3,) and (3, 4), built from parameter arrays.

Each case gives a factory from parameters to a distribution, so that an isolated element can be built by
indexing the parameters (see `element_params`).
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from stats_toolbox.condition.core import (
    Bounds,
    CensoredDistribution,
    TruncatedDistribution,
)
from stats_toolbox.core import Distribution
from stats_toolbox.non_parametric.core import KDEDistribution, LinearApproxDistribution
from stats_toolbox.parametric.implem import Beta, Exponential, Gamma, Normal

SHAPES = [(), (3,), (3, 4)]
ALL_METHODS = ("pdf", "cdf", "icdf", "cf")

# Parameters with a leading axis of points, which is not part of the distribution shape
LEADING_AXIS_PARAMS = {"samples"}


def linear_approx(params: dict, per_element_grid: bool) -> LinearApproxDistribution:
    """Discretization of a Normal distribution, on a grid shared by all elements or on a grid per element"""
    normal = Normal(params["mean"], params["std"])
    shape = normal.shape
    expand = (1,) * len(shape)

    def as_points(grid):
        return grid.reshape(grid.shape + expand)  # (n_grid, 1, ..., 1)

    def per_element(grid):
        return np.broadcast_to(as_points(grid), grid.shape + shape).copy()

    dist = LinearApproxDistribution(shape)

    if per_element_grid:
        z = np.linspace(-8, 8, 201)
        x_grid = normal.mean + np.sqrt(normal.var) * as_points(z)  # (n_grid, *shape)
        dist.set_method("pdf", x_grid, normal.pdf(x_grid))
        dist.set_method("cdf", x_grid, normal.cdf(x_grid))
    else:
        x_grid = np.linspace(-15, 15, 401)
        dist.set_method("pdf", x_grid, normal.pdf(as_points(x_grid)))
        dist.set_method("cdf", x_grid, normal.cdf(as_points(x_grid)))

    p_grid = np.linspace(0.001, 0.999, 201)
    t_grid = np.linspace(-10, 10, 401)
    p_x = per_element(p_grid) if per_element_grid else p_grid
    t_x = per_element(t_grid) if per_element_grid else t_grid
    dist.set_method("icdf", p_x, normal.icdf(as_points(p_grid)))
    dist.set_method("cf", t_x, normal.cf(as_points(t_grid)))
    dist.set_property("mean", params["mean"])
    dist.set_property("var", params["std"] ** 2)
    return dist


@dataclass
class Case:
    name: str
    factory: Callable[[dict], Distribution]
    make_params: Callable[[np.random.Generator, tuple], dict]
    methods: tuple[str, ...]


def normal_params(rng, shape):
    return {
        "mean": np.asarray(rng.normal(size=shape)),
        "std": np.asarray(rng.uniform(0.5, 1.5, size=shape)),
    }


def bounds_params(rng, shape):
    return {
        "lower": np.asarray(rng.uniform(-2, 0, size=shape)),
        "upper": np.asarray(rng.uniform(0.5, 3, size=shape)),
    }


CASES = [
    Case(
        "normal",
        lambda p: Normal(p["mean"], p["std"]),
        normal_params,
        ALL_METHODS,
    ),
    Case(
        "exponential",
        lambda p: Exponential(p["mean"]),
        lambda rng, shape: {"mean": np.asarray(rng.uniform(0.5, 2, size=shape))},
        ALL_METHODS,
    ),
    Case(
        "gamma",
        lambda p: Gamma(p["alpha"], p["theta"]),
        lambda rng, shape: {
            "alpha": np.asarray(rng.uniform(2, 5, size=shape)),
            "theta": np.asarray(rng.uniform(0.5, 2, size=shape)),
        },
        ALL_METHODS,
    ),
    Case(
        "beta",
        lambda p: Beta(p["alpha"], p["beta"]),
        lambda rng, shape: {
            "alpha": np.asarray(rng.uniform(2, 5, size=shape)),
            "beta": np.asarray(rng.uniform(2, 5, size=shape)),
        },
        ("pdf", "cdf", "icdf"),
    ),
    Case(
        "kde",
        lambda p: KDEDistribution(p["samples"], p["kernel_std"]),
        lambda rng, shape: {
            "samples": rng.normal(size=(50, *shape)),
            "kernel_std": np.asarray(rng.uniform(0.3, 0.8, size=shape)),
        },
        ("pdf", "cdf", "cf"),
    ),
    Case(
        "linear_shared_grid",
        lambda p: linear_approx(p, per_element_grid=False),
        normal_params,
        ALL_METHODS,
    ),
    Case(
        "linear_per_element_grid",
        lambda p: linear_approx(p, per_element_grid=True),
        normal_params,
        ALL_METHODS,
    ),
    Case(
        "truncated_normal",
        lambda p: TruncatedDistribution(
            Normal(p["mean"], p["std"]), Bounds(p["mean"] - 1, p["mean"] + 2)
        ),
        normal_params,
        ("pdf", "cdf", "icdf"),
    ),
    Case(
        "truncated_linear",
        lambda p: TruncatedDistribution(
            linear_approx(p, per_element_grid=False), Bounds(-1.0, 2.0)
        ),
        normal_params,
        ("pdf", "cdf", "icdf"),
    ),
    Case(
        "censored_normal",
        lambda p: CensoredDistribution(
            Normal(p["mean"], p["std"]), Bounds(p["mean"] - 1, p["mean"] + 1)
        ),
        normal_params,
        ("cdf", "icdf"),
    ),
    # Bounds enlarge a scalar baseline to the shape of the distribution
    Case(
        "truncated_enlarged",
        lambda p: TruncatedDistribution(
            Normal(0.5, 1.2), Bounds(p["lower"], p["upper"])
        ),
        bounds_params,
        ("pdf", "cdf", "icdf"),
    ),
    Case(
        "censored_enlarged",
        lambda p: CensoredDistribution(
            Normal(0.5, 1.2), Bounds(p["lower"], p["upper"])
        ),
        bounds_params,
        ("cdf", "icdf"),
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


@pytest.fixture(params=SHAPES, ids=lambda s: f"shape{s}")
def shape(request):
    return request.param


@pytest.fixture(params=CASES, ids=lambda c: c.name)
def built(request, shape) -> Built:
    case = request.param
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
