import numpy as np

from core import labels
from core.base import ParametricDistribution
from core.schemas import Parameters
from core.typing import BroadcastableFloat, Density, Probability, Value


class Exponential(ParametricDistribution):
    def __init__(self, mean: BroadcastableFloat):

        self.params = Parameters({labels.MEAN: mean})

    @property
    def mean(self) -> BroadcastableFloat:
        return self.params.get(labels.MEAN)

    def pdf(self, x: Value) -> Density:
        return (1 / self.mean) * np.exp(-x / self.mean)

    def cdf(self, x: Value) -> Density:
        return 1 - np.exp(-x / self.mean)

    def icdf(self, x: Probability) -> Value:
        return -np.log(1 - x) * self.mean
