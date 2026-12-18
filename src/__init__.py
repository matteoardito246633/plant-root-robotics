"""
RootLens — Plant Root Segmentation & Analysis Package.

This package provides tools for automated plant root segmentation
and feature extraction from petri dish images using a U-Net model.

Modules
-------
data_processing
    Image loading, preprocessing, and petri dish detection.
model
    U-Net model loading and inference pipeline.
feature_extraction
    Per-lane root length, path, and confidence extraction.
database
    SQLite database for storing images and predictions.
cli
    Command-line interface for inference.
"""

from .data_processing import load_image_pipeline  # noqa: F401
from .feature_extraction import extract_root_features  # noqa: F401
from .model import load_model_pipeline, predict, run_pipeline  # noqa: F401
