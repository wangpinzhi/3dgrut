"""Minimal viewer element stubs for local imports.

This module provides a tiny subset of nerfstudio's viewer API so modules can
be imported in environments where the full viewer stack is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class _SliderEvent:
    """Event payload passed to slider callbacks."""

    value: float


class ViewerSlider:
    """Lightweight drop-in replacement for nerfstudio's viewer slider."""

    def __init__(
        self,
        name: str,
        default_value: float,
        min_value: float,
        max_value: float,
        step: float,
        cb_hook: Optional[Callable[[_SliderEvent], None]] = None,
    ) -> None:
        self.name = name
        self.default_value = float(default_value)
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.step = float(step)
        self.cb_hook = cb_hook
        self.value = self.default_value

    def set_value(self, value: float) -> None:
        """Set slider value and notify callback, if provided."""
        self.value = float(value)
        if self.cb_hook is not None:
            self.cb_hook(_SliderEvent(value=self.value))

    def __float__(self) -> float:
        return float(self.value)


__all__ = ["ViewerSlider"]

