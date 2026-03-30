"""
Autofocus Microscopy - Contrast-based autofocus for microscopy image stacks.

This package provides tools for identifying the sharpest frames in multi-layer
microscopy image stacks using various focus metrics.
"""

__version__ = "1.0.0"
__author__ = "eternalumin"
__license__ = "MIT"

from autofocus.algorithm import (
    laplacian_variance,
    tenengrad,
    brenner,
    compute_focus_map,
    find_optimal_frame,
)
from autofocus.stack import ImageStack

__all__ = [
    "laplacian_variance",
    "tenengrad",
    "brenner",
    "compute_focus_map",
    "find_optimal_frame",
    "ImageStack",
]
