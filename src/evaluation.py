"""
Evaluation Module for RootLens.

Provides visualization utilities for displaying segmentation
results with annotated root paths and confidence scores.
"""

import logging

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.morphology import skeletonize

from .feature_extraction import extract_root_features
from .model import run_pipeline

logger = logging.getLogger(__name__)


def visualize_pipeline(model, image):
    """Run the pipeline and display an annotated visualization.

    Runs the full inference pipeline, extracts root features,
    and displays the results with skeleton overlay, root paths,
    and per-lane confidence labels.

    :param model: Loaded Keras model.
    :type model: tensorflow.keras.Model
    :param image: Grayscale input image.
    :type image: numpy.ndarray
    """
    logger.info("Starting visualization pipeline")
    output = run_pipeline(model, image)

    mask = output["mask"]
    prob_map = output["probability_map"]

    lengths, paths, confidences = extract_root_features(mask, prob_map)

    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    skel = skeletonize(mask > 0)

    ys, xs = np.where(skel > 0)
    vis[ys, xs] = [50, 50, 180]

    for lane, path in enumerate(paths):
        for i in range(1, len(path)):
            y0, x0 = path[i - 1]
            y1, x1 = path[i]

            cv2.line(vis, (x0, y0), (x1, y1), (255, 255, 255), 1)

        if path:
            cv2.putText(
                vis,
                f"L{lane+1} C:{confidences[lane]:.2f}",
                (path[0][1], path[0][0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

    logger.info("Visualization complete — displaying results")
    plt.imshow(vis)
    plt.title("Plant Root Analysis")
    plt.show()
