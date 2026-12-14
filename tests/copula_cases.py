"""
Catalogue of the copulas tested by the copula test files. To add a copula, append a CopulaCase to COPULA_CASES.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from stats_toolbox.copula import (
    ClaytonCopula,
    Copula,
    GaussianCopula,
    IndependenceCopula,
)


@dataclass(frozen=True)
class CopulaCase:
    name: str
    factory: Callable[[dict], Copula]
    make_params: Callable[[np.random.Generator, tuple, int], dict]
    cdf_shapes: list[tuple] | None = None  # None: the cdf is available for every shape
    shapes: list[tuple] = field(default_factory=lambda: [(), (3,)])
    dims: list[int] = field(default_factory=lambda: [2, 3])

    def has_cdf(self, shape: tuple) -> bool:
        return self.cdf_shapes is None or shape in self.cdf_shapes

    def build(self, shape: tuple, dim: int) -> Copula:
        return self.factory(self.make_params(np.random.default_rng(0), shape, dim))


def random_corr(rng: np.random.Generator, shape: tuple, dim: int) -> np.ndarray:
    """Valid correlation matrices, shape (dim, dim, *shape): A A^T normalised, A of shape (*shape, dim, dim)."""
    a = rng.normal(size=(*shape, dim, dim))
    cov = a @ np.swapaxes(a, -1, -2)
    std = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
    corr = cov / (std[..., :, None] * std[..., None, :])
    return np.moveaxis(corr, (-2, -1), (0, 1))


COPULA_CASES = [
    CopulaCase(
        "independence",
        factory=lambda p: IndependenceCopula(**p),
        make_params=lambda rng, shape, dim: {"dim": dim},
        shapes=[()],
    ),
    CopulaCase(
        "gaussian",
        factory=lambda p: GaussianCopula(**p),
        make_params=lambda rng, shape, dim: {"corr": random_corr(rng, shape, dim)},
        cdf_shapes=[()],
    ),
    CopulaCase(
        "clayton",
        factory=lambda p: ClaytonCopula(**p),
        make_params=lambda rng, shape, dim: {
            "theta": rng.uniform(0.5, 5.0, size=shape),
            "dim": dim,
        },
    ),
]


def case_params():
    """(case, shape, dim) triples, with readable ids."""
    return [
        (case, shape, dim)
        for case in COPULA_CASES
        for shape in case.shapes
        for dim in case.dims
    ]


def case_ids():
    return [f"{c.name}-{s}-d{d}" for c, s, d in case_params()]
