from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

from stats_toolbox.distribution.core import Distribution, as_rng
from stats_toolbox.distribution.utils import (
    check_finite,
    check_positive,
    read_only_array,
)
from stats_toolbox.errors import UnsupportedOperationError
from stats_toolbox.numpy_engine.checks import (
    check_shapes,
    check_sufficient_size,
)
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    RngLike,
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

    _samples: NDArray[np.float64]
    _kernel_std: NDArray[np.float64]

    def __init__(self, samples: Value, kernel_std: BroadcastableFloat):
        samples = read_only_array(samples)
        check_sufficient_size(samples, axis=0, min_size=1)
        check_finite("samples", samples)
        self._samples = samples

        kernel_std = read_only_array(kernel_std)
        check_shapes(kernel_std.shape, self.shape, mode="broadcast_to")
        check_positive("kernel_std", kernel_std)
        self._kernel_std = np.broadcast_to(kernel_std, self.shape)

    @property
    def samples(self) -> NDArray[np.float64]:
        """Observed samples. Shape (n_samples,m1,m2,...,mN)"""
        return self._samples

    @property
    def kernel_std(self) -> NDArray[np.float64]:
        """Standard deviation of the kernel. Shape (m1,m2,...,mN)"""
        return self._kernel_std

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
        raise UnsupportedOperationError.of("icdf", self)

    def _cf(self, t: Frequency) -> CharacteristicValue:
        # Gaussian kernel contributes a gaussian factor, the samples an empirical characteristic function
        samples = np.moveaxis(self.samples, 0, -1)  # (m1,...,mN,n_samples)
        empirical_cf = np.exp(1j * t[..., np.newaxis] * samples).mean(axis=-1)
        return np.exp(-((self.kernel_std * t) ** 2) / 2) * empirical_cf

    def sample_broadcast(self, n: int, shape: Shape, rng: RngLike = None) -> Value:
        check_shapes(self.shape, shape, mode="broadcast_to")
        rng = as_rng(rng)

        # Brodcast samples to potential new axes given by shape
        n_samples = self.samples.shape[0]
        new_axes = (1,) * (len(shape) - len(self.shape))
        samples = self.samples.reshape((n_samples, *new_axes, *self.shape))

        # Pick a random observed sample for each element
        size = (n, *shape)
        indexes = rng.integers(0, n_samples, size=size)
        picked = np.take_along_axis(samples, indexes, axis=0)

        # Add kernel noise on the picked samples
        return picked + rng.normal(size=size) * self.kernel_std
