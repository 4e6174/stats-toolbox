from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

from stats_toolbox.core import Distribution
from stats_toolbox.numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sufficient_size,
)
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Shape,
    Value,
)


class KDEDistribution(Distribution):
    """Gaussian kernel density estimation, built independently for each element of the distribution shape.

    Args:
        samples (Value): Observed samples. Shape (n_samples,m1,m2,...,mN)
        kernel_std (BroadcastableFloat): Standard deviation of the gaussian kernel (bandwidth),
            broadcastable to (m1,m2,...,mN)
    """

    samples: Value
    kernel_std: BroadcastableFloat

    def __init__(self, samples: Value, kernel_std: BroadcastableFloat):
        samples = np.array(samples, dtype=np.float64)
        check_sufficient_size(samples, axis=0, min_size=1)
        check_no_nan(samples)
        self.samples = samples

        check_shapes(np.shape(kernel_std), self.shape, mode="broadcast_to")
        if not np.all(np.asarray(kernel_std) > 0):
            raise ValueError("Kernel standard deviation must be strictly positive")
        self.kernel_std = np.broadcast_to(
            np.asarray(kernel_std, dtype=np.float64), self.shape
        )

    @staticmethod
    def _gaussian_pdf(z: NDArray) -> NDArray:
        """Density of the standard normal distribution"""
        return np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)

    @staticmethod
    def _gaussian_cdf(z: NDArray) -> NDArray:
        """Cumulative distribution function of the standard normal distribution"""
        return (1 / 2) * (1 + erf(z / np.sqrt(2)))

    @property
    def shape(self) -> Shape:
        return self.samples.shape[1:]

    @property
    def mean(self) -> BroadcastableFloat:
        return self.samples.mean(axis=0)

    @property
    def var(self) -> BroadcastableFloat:
        return self.samples.var(axis=0) + self.kernel_std**2

    def _kernel_average(
        self, x: Value, kernel: Callable[[NDArray], NDArray]
    ) -> NDArray:
        """Average of the standardized kernel over the samples, added as a last dimension"""
        x = x[..., np.newaxis]  # (...,m1,...,mN,1)
        samples = np.moveaxis(self.samples, 0, -1)  # (m1,...,mN,n_samples)
        kernel_std = self.kernel_std[..., np.newaxis]  # (m1,...,mN,1)
        return kernel((x - samples) / kernel_std).mean(axis=-1)

    def _pdf(self, x: Value) -> Density:
        return self._kernel_average(x, self._gaussian_pdf) / self.kernel_std

    def _cdf(self, x: Value) -> Probability:
        return self._kernel_average(x, self._gaussian_cdf)

    def _icdf(self, x: Probability) -> Value:
        raise NotImplementedError("ICDF is not accessible for KDE distributions")

    def _cf(self, t: Frequency) -> CharacteristicValue:
        # Gaussian kernel contributes a gaussian factor, the samples an empirical characteristic function
        samples = np.moveaxis(self.samples, 0, -1)  # (m1,...,mN,n_samples)
        empirical_cf = np.exp(1j * t[..., np.newaxis] * samples).mean(axis=-1)
        return np.exp(-((self.kernel_std * t) ** 2) / 2) * empirical_cf

    def sample(self, n: int) -> Value:
        # Pick a random observed sample for each element, then add the kernel noise
        size = (n, *self.shape)
        indexes = np.random.randint(0, self.samples.shape[0], size=size)
        picked = np.take_along_axis(self.samples, indexes, axis=0)
        return picked + np.random.normal(size=size) * self.kernel_std
