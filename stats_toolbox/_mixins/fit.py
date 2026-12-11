from abc import ABC, abstractmethod
from typing import Self

from stats_toolbox.errors import NotFittedError


class FitMixin(ABC):
    """Object that can be created empty and fitted in place with fit, which subclasses implement.

    Subclasses make their constructor arguments optional, and call _set_fitted at the end of the constructor
    if they were given, and at the end of fit.

    The host class must inherit from NamingMixin (for self.name) and call _check_ready() at the start of its
    public operations.
    """

    _is_fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        """Whether the object holds a fitted state."""
        return self._is_fitted

    @abstractmethod
    def fit(self, *args, **kwargs) -> Self:
        """Fit the object in place and return it.

        Implementations validate and compute the new state first, assign it last so that a failure leaves the
        object unchanged, then call _set_fitted and return self.
        """

    def _set_fitted(self) -> None:
        """Mark the object as fitted."""
        self._is_fitted = True

    def _check_fitted(self) -> None:
        """Raise NotFittedError if the object is not fitted."""
        if not self._is_fitted:
            raise NotFittedError(
                f"{self.name} is not fitted: call fit first"  # type: ignore[attr-defined]
            )

    def _check_ready(self) -> None:
        # Hook called by the host class before its public operations
        self._check_fitted()

    def __repr__(self) -> str:
        if not self._is_fitted:
            return f"{self.name} (not fitted)"  # type: ignore[attr-defined]
        return super().__repr__()
