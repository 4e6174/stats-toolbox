import numpy as np
from numpy.typing import NDArray
from scipy.fft import fft, ifft

from stats_toolbox.core import Distribution
from stats_toolbox.parametric import Normal


def convolution_gaussian(distribs: list[Distribution]) -> Distribution:
    means = [distrib.mean for distrib in distribs]
    vars = [distrib.var for distrib in distribs]
    return Normal(mean=sum(means), std=np.sqrt(sum(vars)))


def convolution_fft(
    distribs: list[Distribution], n_steps: int, quantile_bounds: tuple[float, float]
) -> tuple[NDArray, NDArray]:
    min_value = sum(distrib.icdf(quantile_bounds[0]) for distrib in distribs)
    max_value = sum(distrib.icdf(quantile_bounds[1]) for distrib in distribs)

    grid = np.linspace(min_value, max_value, n_steps)

    pdfs = [distrib.pdf(grid) for distrib in distribs]

    fourier_values = np.prod([fft(pdf) for pdf in pdfs])
    out_pdf = ifft(fourier_values)

    return grid, out_pdf
