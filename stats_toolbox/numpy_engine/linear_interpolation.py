from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stats_toolbox.numpy_engine.checks import (
    check_no_nan,
    check_shapes,
    check_sorted_ascending,
    check_sufficient_size,
)
from stats_toolbox.numpy_engine.utils import (
    IndexSearchResults,
    expand_single_slice,
    multi_dim_index_search,
    multi_dim_value_search,
)


def linear_interpolation(
    x: NDArray[np.float64] | float,
    x_grid: NDArray[np.float64],
    y_grid: NDArray[np.float64],
    outside: Literal["extrapolate", "fill", "clip"] = "extrapolate",
    fill_value: float = np.nan,
    make_checks: bool = True,
) -> NDArray[np.float64] | np.float64:

    if make_checks:
        check_shapes(x_grid, y_grid, mode="strict")

        check_sufficient_size(x_grid, axis=0, min_size=2)

        check_no_nan(x)
        check_no_nan(x_grid)
        check_no_nan(y_grid)

        check_sorted_ascending(x_grid, strict=True)

        check_shapes(expand_single_slice(x, x_grid)[0], x_grid, mode="secondary_dims")

    # Search the corresponding index of the x values in the grid
    index_search_results: IndexSearchResults = multi_dim_index_search(x, x_grid)

    # Get the lower and upper values in the x grid surrounding each requested value
    x_inf = multi_dim_value_search(index_search_results.indexes, x_grid)
    x_sup = multi_dim_value_search(index_search_results.indexes + 1, x_grid)

    # Get the corresponding lower and upper values in the y grid
    y_inf = multi_dim_value_search(index_search_results.indexes, y_grid)
    y_sup = multi_dim_value_search(index_search_results.indexes + 1, y_grid)

    # Compute coefficient of the interpolation
    alpha = (x - x_inf) / (x_sup - x_inf)
    if outside == "clip":
        alpha = np.clip(alpha, 0, 1)
    # Apply the coefficient to get the y values interpolated
    y = y_inf + alpha * (y_sup - y_inf)

    if outside == "fill":
        y = np.where(index_search_results.outside_values, fill_value, y)

    # Convert 0-d arrays to numpy scalars, for consistent outputs with scalar inputs
    return y[()]
