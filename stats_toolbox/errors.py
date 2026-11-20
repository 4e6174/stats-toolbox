"""Exceptions raised by the package. They all inherit from StatsToolboxError, and from ValueError when relevant."""


class StatsToolboxError(Exception):
    """Base class of the errors raised by the package."""


class ShapeError(StatsToolboxError, ValueError):
    """Error raised when an array has an unexpected shape or number of dimensions."""


class BroadcastError(ShapeError):
    """Error raised when shapes cannot be broadcast together."""


class InvalidArgumentError(StatsToolboxError, ValueError):
    """Error raised when an argument has a value outside of its domain."""


class GridError(StatsToolboxError, ValueError):
    """Error raised when a grid is invalid: too few points, NaN values, unsorted, or non positive step."""


class UnsupportedOperationError(StatsToolboxError, NotImplementedError):
    """Error raised when an operation is not available for an object."""
