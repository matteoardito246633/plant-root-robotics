"""
Model Module for RootLens.

Handles loading the U-Net segmentation model, running patch-based
inference, and assembling the full prediction pipeline.
"""

import logging
import os

import cv2
import numpy as np
from patchify import unpatchify
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, models

logger = logging.getLogger(__name__)

# Single source of truth for the patch size lives in data_processing. The
# try/except keeps model.py importable both as a package module (cli/app)
# and as a top-level module run directly by the training scripts.
try:
    from .data_processing import PATCH_SIZE, patchify_image
except ImportError:  # imported as a top-level module (e.g. by train.py)
    from data_processing import PATCH_SIZE, patchify_image

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    f"Matteo_246633_unet_model_{PATCH_SIZE}px.h5",
)

# Name the default model is registered under.
DEFAULT_MODEL_NAME = os.path.basename(MODEL_PATH)


def f1(y_true, y_pred):
    """Compute the F1 score metric for model evaluation.

    Required as a custom object when loading the saved model.

    :param y_true: Ground truth labels.
    :type y_true: tensorflow.Tensor
    :param y_pred: Predicted labels.
    :type y_pred: tensorflow.Tensor
    :returns: F1 score as a scalar tensor.
    :rtype: tensorflow.Tensor
    """

    def recall_m(y_true, y_pred):
        TP = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
        Positives = K.sum(K.round(K.clip(y_true, 0, 1)))
        return TP / (Positives + K.epsilon())

    def precision_m(y_true, y_pred):
        TP = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
        Pred_Positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
        return TP / (Pred_Positives + K.epsilon())

    precision = precision_m(y_true, y_pred)
    recall = recall_m(y_true, y_pred)
    return 2 * (precision * recall) / (precision + recall + K.epsilon())


def simple_unet_model(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS):
    """Build a small U-Net for binary segmentation.

    Three encoder blocks, a bottleneck, and three decoder blocks with
    skip connections, ending in a single-channel sigmoid head.

    :param IMG_HEIGHT: Input patch height in pixels.
    :type IMG_HEIGHT: int
    :param IMG_WIDTH: Input patch width in pixels.
    :type IMG_WIDTH: int
    :param IMG_CHANNELS: Number of input channels (1 for grayscale).
    :type IMG_CHANNELS: int
    :returns: An uncompiled Keras U-Net model.
    :rtype: tensorflow.keras.Model
    """
    inputs = layers.Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    # Encoding
    c1 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    c1 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(c1)
    p1 = layers.MaxPooling2D((2, 2))(c1)

    c2 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(p1)
    c2 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c2)
    p2 = layers.MaxPooling2D((2, 2))(c2)

    c3 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p2)
    c3 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c3)
    p3 = layers.MaxPooling2D((2, 2))(c3)

    # Bottleneck
    b = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(p3)
    b = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(b)

    # Decoding
    u3 = layers.UpSampling2D((2, 2))(b)
    u3 = layers.Concatenate()([u3, c3])
    c4 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(u3)
    c4 = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c4)

    u2 = layers.UpSampling2D((2, 2))(c4)
    u2 = layers.Concatenate()([u2, c2])
    c5 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(u2)
    c5 = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c5)

    u1 = layers.UpSampling2D((2, 2))(c5)
    u1 = layers.Concatenate()([u1, c1])
    c6 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(u1)
    c6 = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(c6)

    # Binary segmentation head: single-channel sigmoid output.
    outputs = layers.Conv2D(1, (1, 1), activation="sigmoid")(c6)

    model = models.Model(inputs=[inputs], outputs=[outputs])
    return model


def load_model_pipeline(model_path=None):
    """Load the U-Net model from disk.

    Loads the model with the custom F1 metric registered. If no path is
    given, the default ``MODEL_PATH`` is used.

    :param model_path: Path to a ``.h5`` model file. Defaults to
        ``MODEL_PATH`` when ``None``.
    :type model_path: str or None
    :returns: Loaded Keras model ready for inference.
    :rtype: tensorflow.keras.Model
    :raises FileNotFoundError: If the model file does not exist.
    """
    path = model_path or MODEL_PATH
    logger.info("Loading model from: %s", path)
    if not os.path.exists(path):
        logger.error("Model file not found: %s", path)
        raise FileNotFoundError(f"Model file not found: {path}")
    model = load_model(path, custom_objects={"f1": f1}, compile=False)
    logger.info("Model loaded successfully")
    return model


def predict(model, image):
    """Run segmentation on an image and return the mask and probability map.

    Splits the image into non-overlapping patches, runs each patch
    through the model, reassembles the full probability map, and
    applies post-processing to clean up small artifacts.

    :param model: Loaded Keras model.
    :type model: tensorflow.keras.Model
    :param image: Input image (grayscale or BGR).
    :type image: numpy.ndarray
    :returns: Tuple of ``(mask, prob_map)`` where mask is a binary
        uint8 array and prob_map contains pixel-level probabilities.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    logger.info(
        "Starting prediction on image: %dx%d",
        image.shape[1],
        image.shape[0],
    )

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        logger.debug("Converted image to grayscale")

    patches = patchify_image(image)

    total_patches = patches.shape[0] * patches.shape[1]
    logger.info(
        "Image split into %d patches (%dx%d grid)",
        total_patches,
        patches.shape[0],
        patches.shape[1],
    )

    preds = []

    for i in range(patches.shape[0]):
        for j in range(patches.shape[1]):
            patch = patches[i, j] / 255.0
            patch = np.expand_dims(np.expand_dims(patch, 0), -1)

            pred = model.predict(patch, verbose=0)[0, :, :, 0]
            preds.append(pred)

    logger.debug("All patches predicted")

    reshaped = np.reshape(
        preds,
        (
            patches.shape[0],
            patches.shape[1],
            PATCH_SIZE,
            PATCH_SIZE,
        ),
    )

    prob_map = unpatchify(reshaped, image.shape)

    mask = (prob_map > 0.5).astype(np.uint8)

    # Clear the image borders, then drop small or thin artifacts.
    mask[0:105, :] = 0
    mask[-50:, :] = 0
    mask[:, 0:25] = 0
    mask[:, -25:] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    removed = 0

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        if area < 100 or (w > h * 1.8 and h < 30):
            mask[labels == i] = 0
            removed += 1

    logger.info(
        "Prediction complete: %d components found, " "%d small artifacts removed",
        num_labels - 1,
        removed,
    )

    return mask, prob_map


def run_pipeline(model, image):
    """Run the full inference pipeline and return results.

    Calls :func:`predict` and computes an overall confidence score
    from the probability map.

    :param model: Loaded Keras model.
    :type model: tensorflow.keras.Model
    :param image: Input image (grayscale or BGR).
    :type image: numpy.ndarray
    :returns: Dictionary with keys ``mask``, ``probability_map``,
        and ``confidence``.
    :rtype: dict
    """
    logger.info("Running full inference pipeline")
    mask, prob_map = predict(model, image)

    confidence_score = float(np.mean(prob_map[mask > 0])) if np.any(mask) else 0.0

    logger.info("Pipeline complete — confidence: %.4f", confidence_score)

    return {
        "mask": mask,
        "probability_map": prob_map,
        "confidence": confidence_score,
    }
