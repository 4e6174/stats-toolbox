"""Behaviors shared by the objects of the library: naming, fitting. Internal, not part of the public API."""

from stats_toolbox._mixins.fit import FitMixin
from stats_toolbox._mixins.naming import NamingMixin

__all__ = ["FitMixin", "NamingMixin"]
