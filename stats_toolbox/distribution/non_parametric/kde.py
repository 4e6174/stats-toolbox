from collections.abc import Callable
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

from stats_toolbox._numpy_engine.checks import (
    check_shapes,
    check_sufficient_size,
)
from stats_toolbox.distribution.core import Distribution
from stats_toolbox.distribution.fit import FitMixin
from stats_toolbox.distribution.utils import (
    as_rng,
    check_finite,
    check_positive,
    read_only_array,
)
from stats_toolbox.errors import UnsupportedOperationError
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


class KDEDistribution(FitMixin, Distribution):
    """Gaussian kernel density estimate from observed samples. The icdf is not available.

    Math:
        f(x) = 1/n * sum_i phi((x - x_i) / h) / h, with x_1..x_n the samples, h the kernel_std and phi the
        standard normal density.

    Args:
        samples (Value | None): Observed samples. Shape (n_samples, *shape). If omitted, the distribution is not
            fitted: call fit before use.
        kernel_std (BroadcastableFloat | None): Bandwidth (standard deviation of the kernel), strictly positive
            and broadcastable to shape. It is kept and used by every fit that does not give its own. If omitted,
            fit chooses it by Scott's rule.
    """

    _cls_default_name: ClassVar[str] = "Kernel Density Estimation"

    _samples: NDArray[np.float64]
    _kernel_std: NDArray[np.float64]
    _default_kernel_std: NDArray[np.float64] | None = None

    def __init__(
        self,
        samples: Value | None = None,
        kernel_std: BroadcastableFloat | None = None,
    ):
        if kernel_std is not None:
            default_kernel_std = read_only_array(kernel_std)
            check_positive("kernel_std", default_kernel_std)
            self._default_kernel_std = default_kernel_std
        if samples is not None:
            self.fit(samples)

    def fit(self, samples: Value, kernel_std: BroadcastableFloat | None = None) -> Self:
        """Set the samples and the bandwidth.

        Args:
            samples (Value): Observed samples. Shape (n_samples, *shape).
            kernel_std (BroadcastableFloat | None): Bandwidth, strictly positive and broadcastable to shape. It
                replaces the one kept by the distribution, which later fits use. If omitted, the one kept, given
                at construction or to a previous fit. If there is none, Scott's rule:
                1.06 * s * n^(-1/5), with s the empirical standard deviation (normalized by n - 1) of the
                samples, which requires at least 2 samples that are not all equal.

        Returns:
            Self: The fitted distribution.
        """
        samples = read_only_array(samples)
        given = kernel_std is not None
        if given:
            kernel_std = read_only_array(kernel_std)
        else:
            kernel_std = self._default_kernel_std
        check_sufficient_size(
            samples, axis=0, min_size=1 if kernel_std is not None else 2
        )
        check_finite("samples", samples)
        shape = samples.shape[1:]

        if kernel_std is None:
            n_samples = samples.shape[0]
            kernel_std = 1.06 * samples.std(axis=0, ddof=1) * n_samples ** (-1 / 5)
        check_shapes(kernel_std.shape, shape, mode="broadcast_to")
        check_positive("kernel_std", kernel_std)

        if given:
            self._default_kernel_std = kernel_std
        self._samples = samples
        self._kernel_std = np.broadcast_to(kernel_std, shape)
        self._set_fitted()
        return self

    @property
    def samples(self) -> NDArray[np.float64]:
        """Observed samples. Shape (n_samples, *shape)."""
        self._check_ready()
        return self._samples

    @property
    def kernel_std(self) -> NDArray[np.float64]:
        """Bandwidth of the kernel. Shape `shape`."""
        self._check_ready()
        return self._kernel_std

    @staticmethod
    def _gaussian_pdf(z: NDArray) -> NDArray:
        """Density of the standard normal distribution."""
        return np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)

    @staticmethod
    def _gaussian_cdf(z: NDArray) -> NDArray:
        """Cdf of the standard normal distribution."""
        return (1 / 2) * (1 + erf(z / np.sqrt(2)))

    @property
    def shape(self) -> Shape:
        return self.samples.shape[1:]

    @property
    def _mean(self) -> BroadcastableFloat:
        return self.samples.mean(axis=0)

    @property
    def _var(self) -> BroadcastableFloat:
        return self.samples.var(axis=0) + self.kernel_std**2

    def _kernel_average(
        self, x: Value, kernel: Callable[[NDArray], NDArray]
    ) -> NDArray:
        """Average over the samples of the kernel applied to the standardized distances to x."""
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
