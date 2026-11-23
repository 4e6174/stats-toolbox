"""Distribution of a sum of independent variables, computed on a grid by Fourier methods.

convolve takes distributions and returns a distribution, following the broadcasting rule of the library.
auto_grid chooses the grid of convolve.
stats_toolbox.convolution.arrays holds the advanced API, on arrays of values sampled on a grid.
"""

from stats_toolbox.convolution.arrays import FourierGrid
from stats_toolbox.convolution.auto_grid import auto_grid
from stats_toolbox.convolution.core import convolve

__all__: list[str] = [
    "FourierGrid",
    "auto_grid",
    "convolve",
]
