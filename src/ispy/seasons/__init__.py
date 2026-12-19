"""Optional seasonal simulations. Install with pip install '.[seasons]'."""

from .generator import Settings, estimate, simulate
from .reference import prepare

__all__ = ["Settings", "estimate", "prepare", "simulate"]
