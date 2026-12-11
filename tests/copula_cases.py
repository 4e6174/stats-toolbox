"""
Catalogue of the copulas tested by the copula test files. To add a copula, append a CopulaCase to COPULA_CASES.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from stats_toolbox.copula import Copula, IndependenceCopula


@dataclass(frozen=True)
class CopulaCase:
    name: str
    factory: Callable[[dict], Copula]
    make_params: Callable[[np.random.Generator, tuple, int], dict]
    has_cdf: bool = True
    shapes: list[tuple] = field(default_factory=lambda: [(), (3,)])
    dims: list[int] = field(default_factory=lambda: [2, 3])

    def build(self, shape: tuple, dim: int) -> Copula:
        return self.factory(self.make_params(np.random.default_rng(0), shape, dim))


COPULA_CASES = [
    CopulaCase(
        "independence",
        factory=lambda p: IndependenceCopula(**p),
        make_params=lambda rng, shape, dim: {"dim": dim},
        shapes=[()],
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
