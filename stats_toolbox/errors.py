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

    @classmethod
    def of(
        cls, operation: str, obj: object, hint: str = ""
    ) -> "UnsupportedOperationError":
        """Error with the message '<operation> is not available for <class of obj>', followed by the hint if any"""
        message = f"{operation} is not available for {type(obj).__name__}"
        return cls(f"{message}: {hint}" if hint else message)


class NotFittedError(StatsToolboxError, RuntimeError):
    """Error raised when an object that must be fitted is used before fit."""
