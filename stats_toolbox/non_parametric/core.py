from typing import Literal

from stats_toolbox.core import Distribution
from stats_toolbox.numpy_engine.linear_interpolation import LinearInterpolator
from stats_toolbox.typing import Density, Probability, Value


class LinearApproxDistribution(Distribution):
    pdf_approx: LinearInterpolator | None
    cdf_approx: LinearInterpolator | None
    icdf_approx: LinearInterpolator | None

    def __init__(self):
        self.pdf_approx = None
        self.cdf_approx = None
        self.icdf_approx = None

    def set_method(
        self,
        method: Literal["pdf", "cdf", "icdf"],
        x_grid: Value | Probability,
        y_grid: Value | Density | Probability,
    ):
        match method:
            case "pdf":
                self.pdf_approx = LinearInterpolator(x_grid, y_grid)
            case "cdf":
                self.cdf_approx = LinearInterpolator(x_grid, y_grid)
            case "icdf":
                self.icdf_approx = LinearInterpolator(x_grid, y_grid)

    def pdf(self, x: Value) -> Density:
        if self.pdf_approx is None:
            msg = "PDF is not set for this object. Please set the method before use."
            raise NotImplementedError(msg)
        return self.pdf_approx(x, outside="fill", fill_value=0)

    def cdf(self, x: Value) -> Probability:
        if self.pdf_approx is None:
            msg = "PDF is not set for this object. Please set the method before use."
            raise NotImplementedError(msg)
        return self.cdf_approx(x, outside="clip")

    def icdf(self, x: Probability) -> Value:
        if self.pdf_approx is None:
            msg = "PDF is not set for this object. Please set the method before use."
            raise NotImplementedError(msg)
        return self.icdf_approx(x, outside="clip")


class KDEDistribution(Distribution): ...
