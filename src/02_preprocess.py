"""
Preprocess raw images + masks into patches for U-Net training.

Reads pairs of raw petri-dish images and their ground-truth root masks,
applies the same cropping and padding as the inference pipeline, then
slices each (image, mask) pair into 256x256 patches and writes them to
disk in the folder layout expected by ``train.py``.

    ...

Patches with empty masks are dropped (no roots → no training signal).
Patch folders are named ``<source-stem>_patch_NNNN`` and written under the
given output directory; ``train.py`` reads each output directory in full.

Usage::

    python src/02_preprocess.py \\
        --images-dir data/raw/train/images \\
        --masks-dir  data/raw/train/masks  \\
        --output-dir data/patches    \\
        --patch-size 256
"""

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from data_processing import load_training_pair, patchify_pair

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def find_pairs(images_dir, masks_dir):
    """Match every image file to a mask file with the same stem."""
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)

    pairs = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        mask_path = None
        for ext in IMAGE_EXTENSIONS:
            candidate = masks_dir / f"{img_path.stem}{ext}"
            if candidate.exists():
                mask_path = candidate
                break

        if mask_path is None:
            logger.warning("No mask found for image %s — skipping", img_path.name)
            continue

        pairs.append((img_path, mask_path))

    logger.info("Found %d image/mask pairs", len(pairs))
    return pairs


def save_patch(out_folder, img_patch, mask_patch):
    """Write one (image.npy, root_mask.png) pair into ``out_folder``."""
    out_folder.mkdir(parents=True, exist_ok=True)

    # image: float32 in [0, 1] — matches what inference feeds the model
    img_normalised = img_patch.astype(np.float32) / 255.0
    np.save(out_folder / "image.npy", img_normalised)

    # mask: PNG, binarised to 0 / 255
    mask_binary = ((mask_patch > 0).astype(np.uint8)) * 255
    cv2.imwrite(str(out_folder / "root_mask.png"), mask_binary)


def preprocess_one(img_path, mask_path, output_dir, patch_size):
    """Process a single (image, mask) pair into patch folders."""
    result = load_training_pair(str(img_path), str(mask_path))
    if result is None:
        logger.warning("Skipping %s — load_training_pair returned None", img_path.name)
        return 0

    img, mask = result
    pairs = patchify_pair(img, mask, patch_size=patch_size, drop_empty=True)

    if not pairs:
        logger.info("No non-empty patches in %s", img_path.name)
        return 0

    # Patch folders are grouped by this stem at train time.
    stem = img_path.stem
    for idx, (img_patch, mask_patch) in enumerate(pairs, start=1):
        folder_name = f"{stem}_patch_{idx:04d}"
        save_patch(Path(output_dir) / folder_name, img_patch, mask_patch)

    logger.info("%s → %d patches", img_path.name, len(pairs))
    return len(pairs)


def main():
    """Parse CLI arguments and patchify every image/mask pair found."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True, help="Folder of raw images")
    parser.add_argument(
        "--masks-dir",
        required=True,
        help="Folder of raw masks (filename stems must match images)",
    )
    parser.add_argument(
        "--output-dir", required=True, help="Where to write the patch folders"
    )
    parser.add_argument("--patch-size", type=int, default=256)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_pairs(args.images_dir, args.masks_dir)
    if not pairs:
        logger.error("No valid pairs found — exiting")
        return

    total = 0
    for img_path, mask_path in pairs:
        total += preprocess_one(img_path, mask_path, output_dir, args.patch_size)

    logger.info("Preprocessing complete — %d patches written to %s", total, output_dir)


if __name__ == "__main__":
    main()
