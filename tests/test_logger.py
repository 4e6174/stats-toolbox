import logging

import numpy as np

from stats_toolbox.convolution import FourierGrid, convolve
from stats_toolbox.distribution import LinearApproxDistribution, Normal
from stats_toolbox.transforms import Bounds, TruncatedDistribution


def test_truncated_linear_approx_logs_warning(caplog):
    baseline = LinearApproxDistribution(shape=())
    baseline.set_method("cdf", np.array([0.0, 1.0]), np.array([0.0, 1.0]))

    with caplog.at_level(logging.WARNING, logger="stats_toolbox"):
        TruncatedDistribution(baseline, Bounds(0.2, 0.8))

    assert any(
        record.name == "stats_toolbox"
        and record.levelno == logging.WARNING
        and "LinearApproxDistribution" in record.getMessage()
        for record in caplog.records
    )


def test_convolve_low_grid_mass_logs_warning(caplog):
    # The grid [-1, 1.5] misses about 23% of the mass of the standard normal distribution
    grid = FourierGrid(-1.0, 0.05, 51)

    with caplog.at_level(logging.WARNING, logger="stats_toolbox"):
        convolve([Normal(0.0, 1.0)], grid)

    assert any(
        record.name == "stats_toolbox"
        and record.levelno == logging.WARNING
        and "convolution grid" in record.getMessage()
        for record in caplog.records
    )
