"""
Data Processing Module for RootLens.

Handles image loading, petri dish detection, cropping,
and padding to prepare images for U-Net inference.
"""

import logging
from patchify import patchify
import cv2
import numpy as np

logger = logging.getLogger(__name__)

PATCH_SIZE = 256


def find_petri_dish_bounds(image):
    """Detect the bounding box of the petri dish in the image.

    Uses Otsu thresholding and contour detection to find the
    largest bright region, assumed to be the petri dish.

    :param image: Input image as a NumPy array (BGR or grayscale).
    :type image: numpy.ndarray
    :returns: Bounding box as ``(x, y, w, h)`` or ``None`` if
        no contours are found.
    :rtype: tuple or None
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        logger.warning("No contours found in image")
        return None

    bbox = cv2.boundingRect(max(contours, key=cv2.contourArea))
    logger.debug("Petri dish bounds: x=%d, y=%d, w=%d, h=%d", *bbox)
    return bbox


def _square_crop_box(x, y, w, h, img_h, img_w):
    """Compute the square crop box for a bounding box, clamped to the image.

    Shared by :func:`crop_to_square` and the inverse-mapping helpers so the
    forward and reverse transforms always agree. ``crop_h``/``crop_w`` may
    be smaller than the nominal square at the image edges (slicing truncates).

    :returns: ``(x1, y1, crop_h, crop_w)`` — crop origin and size.
    :rtype: tuple[int, int, int, int]
    """
    size = max(w, h)
    cx, cy = x + w // 2, y + h // 2
    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    crop_h = min(size, img_h - y1)
    crop_w = min(size, img_w - x1)
    return x1, y1, crop_h, crop_w


def crop_to_square(image, x, y, w, h):
    """Crop the image to a square region centered on the bounding box.

    The square size is determined by ``max(w, h)``. The crop is
    clamped to image boundaries to avoid negative indices.

    :param image: Input image as a NumPy array.
    :type image: numpy.ndarray
    :param x: X coordinate of the bounding box top-left corner.
    :type x: int
    :param y: Y coordinate of the bounding box top-left corner.
    :type y: int
    :param w: Width of the bounding box.
    :type w: int
    :param h: Height of the bounding box.
    :type h: int
    :returns: Cropped square image.
    :rtype: numpy.ndarray
    """
    img_h, img_w = image.shape[:2]
    x1, y1, crop_h, crop_w = _square_crop_box(x, y, w, h, img_h, img_w)

    cropped = image[y1 : y1 + crop_h, x1 : x1 + crop_w]
    logger.debug(
        "Cropped to square: %dx%d",
        cropped.shape[1],
        cropped.shape[0],
    )
    return cropped


def pad_to_patch_size(image, patch_size=PATCH_SIZE):
    """Pad the image so its dimensions are divisible by patch_size.

    Padding is applied symmetrically using zero-valued border pixels.

    :param image: Input image as a NumPy array.
    :type image: numpy.ndarray
    :param patch_size: Target patch size. Defaults to 256.
    :type patch_size: int
    :returns: Padded image with dimensions divisible by ``patch_size``.
    :rtype: numpy.ndarray
    """
    h, w = image.shape[:2]

    pad_h = (patch_size - h % patch_size) % patch_size
    pad_w = (patch_size - w % patch_size) % patch_size

    padded = cv2.copyMakeBorder(
        image,
        pad_h // 2,
        pad_h - pad_h // 2,
        pad_w // 2,
        pad_w - pad_w // 2,
        cv2.BORDER_CONSTANT,
        value=0,
    )

    logger.debug(
        "Padded image from %dx%d to %dx%d",
        w,
        h,
        padded.shape[1],
        padded.shape[0],
    )
    return padded


def preprocess_array(image):
    """Detect the petri dish, crop to a square, and pad to patch size.

    Shared core used by both the inference pipeline and the dashboard.
    The input is expected to be a grayscale image; ``find_petri_dish_bounds``
    handles the grayscale case directly, so no colour conversion is needed.

    :param image: Grayscale image as a NumPy array.
    :type image: numpy.ndarray
    :returns: Preprocessed (cropped + padded) image, or ``None`` if no
        petri dish could be detected.
    :rtype: numpy.ndarray or None
    """
    bbox = find_petri_dish_bounds(image)
    if bbox is None:
        return None
    cropped = crop_to_square(image, *bbox)
    return pad_to_patch_size(cropped)


def _processing_geometry(original):
    """Recover the crop + pad geometry that ``preprocess_array`` applies.

    Recomputes (deterministically, from the same dish detection) where the
    cropped region sits in ``original`` and how much padding was added, so
    masks and points produced in processed space can be mapped back.

    :param original: The original, uncropped grayscale image.
    :type original: numpy.ndarray
    :returns: ``(x1, y1, crop_h, crop_w, top, left)`` — crop origin and
        size in original coordinates, plus the top/left padding offsets.
    :rtype: tuple[int, int, int, int, int, int]
    """
    orig_h, orig_w = original.shape[:2]
    bbox = find_petri_dish_bounds(original)
    if bbox is None:
        # No dish detected → processing was pad-only (no crop).
        x1, y1, crop_h, crop_w = 0, 0, orig_h, orig_w
    else:
        x1, y1, crop_h, crop_w = _square_crop_box(*bbox, orig_h, orig_w)

    pad_h = (PATCH_SIZE - crop_h % PATCH_SIZE) % PATCH_SIZE
    pad_w = (PATCH_SIZE - crop_w % PATCH_SIZE) % PATCH_SIZE
    return x1, y1, crop_h, crop_w, pad_h // 2, pad_w // 2


def deprocess_mask(processed_mask, original):
    """Map a mask from processed space back to the original image space.

    Inverts the crop + pad of :func:`preprocess_array`, so an
    ``(original image, mask)`` pair can be stored at full, uncropped
    resolution — the same form the training preprocessing expects and that a
    manually added pair would take.

    :param processed_mask: Mask in processed (model) coordinates.
    :type processed_mask: numpy.ndarray
    :param original: The original, uncropped grayscale image.
    :type original: numpy.ndarray
    :returns: Mask with the same height and width as ``original``.
    :rtype: numpy.ndarray
    """
    orig_h, orig_w = original.shape[:2]
    x1, y1, crop_h, crop_w, top, left = _processing_geometry(original)

    full = np.zeros((orig_h, orig_w), dtype=processed_mask.dtype)
    full[y1 : y1 + crop_h, x1 : x1 + crop_w] = processed_mask[
        top : top + crop_h, left : left + crop_w
    ]
    return full


def load_image_pipeline(img_path):
    """Load and preprocess an image for inference.

    Loads a grayscale image from disk, detects the petri dish,
    crops to a square, and pads to the model's patch size.

    :param img_path: Path to the input image file.
    :type img_path: str
    :returns: Preprocessed image ready for inference, or ``None``
        if the image could not be loaded or processed.
    :rtype: numpy.ndarray or None
    """
    logger.info("Loading image from: %s", img_path)
    raw = cv2.imread(img_path, 0)

    if raw is None:
        logger.error("Failed to load image: %s", img_path)
        return None

    logger.info("Image loaded: %dx%d", raw.shape[1], raw.shape[0])

    padded = preprocess_array(raw)
    if padded is None:
        logger.error("Could not detect petri dish bounds in: %s", img_path)
        return None

    logger.info(
        "Image preprocessing complete: %dx%d",
        padded.shape[1],
        padded.shape[0],
    )
    return padded


def patchify_image(image, patch_size=PATCH_SIZE):
    """Split a preprocessed image into non-overlapping patches.

    :returns: 4D array of shape (rows, cols, patch_size, patch_size).
    """
    return patchify(image, (patch_size, patch_size), step=patch_size)


def patchify_pair(image, mask, patch_size=PATCH_SIZE, drop_empty=True):
    """Patchify an (image, mask) pair for training.

    :param drop_empty: If True, skip patches whose mask is all zero.
    :returns: list of (img_patch, mask_patch) tuples.
    """
    img_patches = patchify_image(image, patch_size)
    mask_patches = patchify_image(mask, patch_size)

    pairs = []
    for i in range(img_patches.shape[0]):
        for j in range(img_patches.shape[1]):
            m = mask_patches[i, j]
            if drop_empty and m.sum() == 0:
                continue
            pairs.append((img_patches[i, j], m))
    return pairs


def load_training_pair(image_path, mask_path):
    """Load and preprocess an (image, mask) pair for training.

    Uses the bbox detected on the image and applies the same crop+pad
    to the mask, so the two stay pixel-aligned.

    :returns: (preprocessed_image, preprocessed_mask) or None on failure.
    """
    raw_img = cv2.imread(image_path, 0)
    raw_mask = cv2.imread(mask_path, 0)
    if raw_img is None or raw_mask is None:
        logger.error("Failed to load image or mask: %s / %s", image_path, mask_path)
        return None

    bbox = find_petri_dish_bounds(raw_img)
    if bbox is None:
        logger.error("Could not detect petri dish bounds in: %s", image_path)
        return None

    # Reuse the image bbox for the mask to keep the pair pixel-aligned.
    img_crop = crop_to_square(raw_img, *bbox)
    mask_crop = crop_to_square(raw_mask, *bbox)
    img_pad = pad_to_patch_size(img_crop)
    mask_pad = pad_to_patch_size(mask_crop)
    return img_pad, mask_pad
