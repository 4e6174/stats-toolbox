from abc import ABC, abstractmethod

from numpy.typing import NDArray


class Distribution(ABC):
    @abstractmethod
    def pdf(x: NDArray) -> NDArray: ...

    @abstractmethod
    def cdf(x: NDArray) -> NDArray: ...
