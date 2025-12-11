"""
Vision-Language Reasoning for Industrial Drawings

A multimodal framework integrating CLIP and Donut for understanding engineering diagrams.
"""

__version__ = "0.1.0"
__author__ = "Vision-Industrial-Drawing Team"

from . import models, data, utils, inference

__all__ = ["models", "data", "utils", "inference"]
