"""Residual gaze association after CLEAR and an optional correction."""
from .correction import evaluate
from .runner import run

__all__ = ["evaluate", "run"]
