from abc import ABC, abstractmethod

from numpy.typing import NDArray

from core.schemas import Parameters


class Distribution(ABC):
    @abstractmethod
    def pdf(x: NDArray) -> NDArray: ...

    @abstractmethod
    def cdf(x: NDArray) -> NDArray: ...

    @abstractmethod
    def icdf(x: NDArray) -> NDArray: ...


class ParametricDistribution(Distribution):
    params: Parameters

    def __init__(self, **kwargs):
        params_dict = {key: value for key, value in kwargs.items()}
        self.params = Parameters(params_dict)
