"""Distribution of a sum of independent variables, computed on a grid by Fourier methods.

convolve takes distributions and returns a distribution, following the broadcasting rule of the library.
stats_toolbox.convolution.arrays holds the advanced API, on arrays of values sampled on a grid.
"""

from stats_toolbox.convolution.arrays import FourierGrid
from stats_toolbox.convolution.core import convolve

__all__: list[str] = [
    "FourierGrid",
    "convolve",
]
