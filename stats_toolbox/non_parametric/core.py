from collections.abc import Callable
from functools import wraps
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

from stats_toolbox.core import Distribution
from stats_toolbox.numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sufficient_size,
)
from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.typing import (
    BroadcastableFloat,
    CharacteristicValue,
    Density,
    Frequency,
    Probability,
    Shape,
    Value,
)


def check_attr_set(attr_name):
    """Vérifie que les attributs de l'instance sont non None avant d'appeler la méthode."""

    def decorator(method):
        @wraps(method)
        def wrapper(self, *args, **kwargs):
            if getattr(self, attr_name, None) is None:
                raise AttributeError(
                    "Method or property is not set. Please set with setter methods before use."
                )
            return method(self, *args, **kwargs)

        return wrapper

    return decorator


class LinearApproxDistribution(Distribution):
    """Distribution whose methods are piecewise linear approximations, set from grids with set_method.

    The grids follow the convention of the numpy engine: axis 0 is the axis of the grid points, and is not part
    of the distribution shape. The methods follow the broadcasting rule of Distribution.
    """

    pdf_approx: LinearInterpolator | None
    cdf_approx: LinearInterpolator | None
    icdf_approx: LinearInterpolator | None
    cf_approx: LinearInterpolator | None
    _mean: NDArray[np.float64] | None
    _var: NDArray[np.float64] | None
    _shape: Shape

    def __init__(self, shape: Shape):
        self._shape = tuple(shape)
        self.pdf_approx = None
        self.cdf_approx = None
        self.icdf_approx = None
        self.cf_approx = None
        self._mean = None
        self._var = None

    def set_property(self, property: Literal["mean", "var"], value: BroadcastableFloat):
        """Set the mean or the variance. Value broadcastable to the shape of the distribution"""
        value = np.asarray(value, dtype=np.float64)
        check_shapes(value.shape, self.shape, mode="broadcast_to")
        match property:
            case "mean":
                self._mean = value
            case "var":
                self._var = value
            case _:
                raise ValueError(f"Unknown property {property!r}")

    def set_method(
        self,
        method: Literal["pdf", "cdf", "icdf", "cf"],
        x_grid: Value | Probability | Frequency,
        y_grid: Value | Density | Probability | CharacteristicValue,
    ):
        """Set a method from its values on a grid.

        Args:
            method: Method to set
            x_grid: Grid of the argument, sorted along the first axis. Shape (n_grid,) shared by all elements,
                or (n_grid, *shape)
            y_grid: Values of the method on the grid. Shape (n_grid, *shape)
        """
        x_grid = np.asarray(x_grid, dtype=np.float64)
        y_grid = np.asarray(
            y_grid, dtype=np.complex128 if method == "cf" else np.float64
        )
        check_shapes(y_grid.shape[1:], self.shape, mode="strict")

        match method:
            case "pdf":
                self.pdf_approx = LinearInterpolator(x_grid, y_grid)
            case "cdf":
                self.cdf_approx = LinearInterpolator(x_grid, y_grid)
            case "icdf":
                self.icdf_approx = LinearInterpolator(x_grid, y_grid)
            case "cf":
                self.cf_approx = LinearInterpolator(x_grid, y_grid)
            case _:
                raise ValueError(f"Unknown method {method!r}")

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    @check_attr_set("_mean")
    def mean(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        return np.broadcast_to(self._mean, self.shape)[()]

    @property
    @check_attr_set("_var")
    def var(self) -> BroadcastableFloat:
        # Read-only view: copy before modifying
        return np.broadcast_to(self._var, self.shape)[()]

    def _interpolate(
        self, interpolator: LinearInterpolator, x: NDArray[np.float64], **kwargs
    ) -> NDArray:
        """Adapter from the broadcasting rule of Distribution to the convention of the numpy engine.

        x has the output shape (*lead, *shape), guaranteed by Distribution._evaluate. The leading axes are
        flattened into one explicit axis of points (L, *shape), L = 1 without leading axis, so that the engine
        never has to guess it.
        """
        lead = x.shape[: x.ndim - len(self.shape)]
        # int(np.prod(lead)) rather than reshape(-1, ...), which is ambiguous when a leading axis has size 0
        flat = x.reshape((int(np.prod(lead)), *self.shape))
        return interpolator(flat, **kwargs).reshape(x.shape)

    @check_attr_set("pdf_approx")
    def _pdf(self, x: Value) -> Density:
        return self._interpolate(self.pdf_approx, x, outside="fill", fill_value=0)

    @check_attr_set("cdf_approx")
    def _cdf(self, x: Value) -> Probability:
        return np.clip(
            self._interpolate(self.cdf_approx, x, outside="extrapolate"), 0, 1
        )

    @check_attr_set("icdf_approx")
    def _icdf(self, x: Probability) -> Value:
        return self._interpolate(self.icdf_approx, x, outside="extrapolate")

    @check_attr_set("cf_approx")
    def _cf(self, t: Frequency) -> CharacteristicValue:
        # The characteristic function vanishes at infinity for a distribution with a density
        return self._interpolate(self.cf_approx, t, outside="fill", fill_value=0)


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
