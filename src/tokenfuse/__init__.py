"""Public facade package for TokenFuse (`import tokenfuse`)."""

from __future__ import annotations

import tfuse as _tfuse
from tfuse import __version__

__all__ = ["__version__"]


def __getattr__(name: str) -> object:
    return getattr(_tfuse, name)
