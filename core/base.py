from abc import ABC, abstractmethod

from core.schemas import Parameters
from core.typing import Density, Probability, Value


class Distribution(ABC):
    @abstractmethod
    def pdf(x: Value) -> Density: ...

    @abstractmethod
    def cdf(x: Value) -> Probability: ...

    @abstractmethod
    def icdf(x: Probability) -> Value: ...


class ParametricDistribution(Distribution):
    params: Parameters

    def __init__(self, **kwargs):
        params_dict = {key: value for key, value in kwargs.items()}
        self.params = Parameters(params_dict)
