"""Independent implementation of arXiv:2610.05734 (not the authors' code)."""

from .core import FreeSpeed, FreeSpeedConfig, ProcessedChunk, cosine_inconsistency
from .pose import absolute_to_increments, increments_to_absolute, process_absolute

__all__ = [
    "FreeSpeed", "FreeSpeedConfig", "ProcessedChunk", "cosine_inconsistency",
    "absolute_to_increments", "increments_to_absolute", "process_absolute",
]

