from typing import ClassVar, Self


class NamingMixin:
    """Name of an object: a default one, that can be overridden with rename."""

    _cls_default_name: ClassVar[str] = "Unnamed"
    _name: str | None = None

    @property
    def default_name(self) -> str:
        """Name used when none was set, a class constant unless a subclass overrides it."""
        return self._cls_default_name

    @property
    def name(self) -> str:
        """Name set with rename, or the default name."""
        return self._name if self._name is not None else self.default_name

    def rename(self, name: str) -> Self:
        """Set the name and return the object itself, to allow chaining."""
        self._name = name
        return self
