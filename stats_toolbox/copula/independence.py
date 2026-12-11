from typing import ClassVar

import numpy as np

from stats_toolbox.copula.core import Copula
from stats_toolbox.errors import InvalidArgumentError
from stats_toolbox.typing import (
    BroadcastableFloat,
    Density,
    Probability,
    RngLike,
    Shape,
    Value,
)
from stats_toolbox.utils import as_rng


class IndependenceCopula(Copula):
    """Copula of independent coordinates, of shape ().

    Math:
        C(u) = prod_i u_i, c(u) = 1
    """

    _cls_default_name: ClassVar[str] = "IndependenceCopula"

    def __init__(self, dim: int) -> None:
        """
        Args:
            dim (int): Dimension, an integer at least 2.
        """
        if isinstance(dim, bool) or not isinstance(dim, (int, np.integer)) or dim < 2:
            raise InvalidArgumentError(f"dim must be an integer >= 2, got {dim!r}")
        self._dim = int(dim)

    @property
    def shape(self) -> Shape:
        return ()

    @property
    def dim(self) -> int:
        return self._dim

    def _pdf(self, u: Value) -> Density:
        return np.ones(np.shape(u)[1:])

    def _cdf(self, u: Value) -> Probability:
        return np.prod(u, axis=0)

    def _sample(self, n: int, shape: Shape, rng: RngLike) -> Value:
        return as_rng(rng).uniform(size=(self.dim, n, *shape))

    @property
    def _kendall_tau(self) -> BroadcastableFloat:
        return np.eye(self.dim)
