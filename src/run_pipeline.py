"""
Local pipeline driver for RootLens model training.

Lives at ``src/run_pipeline.py`` next to ``02_preprocess.py`` and
``train.py``. Data and trained models live at the project root, parallel
to ``src/`` (so the trained ``.h5`` ends up where ``model.py`` already
looks for it).

    1. Preprocess  — raw images + masks → patch folders
    2. Train       — patch folders → trained .h5 model + metrics.json
    3. Evaluate    — (stub) compute metrics on a held-out set
    4. Register    — (stub) move the model to the registry if it passes

Each step runs as a separate subprocess so the same scripts drop into
Airflow tasks / Azure ML pipeline components later with no code changes.
A subprocess failure aborts the rest of the pipeline.

Usage (from any working directory)::

    python src/run_pipeline.py
"""

import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration — edit these for your local setup
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).parent  # src/
PROJECT_ROOT = SRC_DIR.parent  # project root (parent of src/)

# Sibling scripts (inside src/)
PREPROCESS_SCRIPT = SRC_DIR / "02_preprocess.py"
TRAIN_SCRIPT = SRC_DIR / "train.py"

# Inputs (project_root/data/raw/...)
# Train pool -- accepted predictions land here; all of it is training data.
RAW_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "train" / "images"
RAW_MASKS_DIR = PROJECT_ROOT / "data" / "raw" / "train" / "masks"
# Validation pool -- static, curated by hand. Never written to automatically.
VAL_IMAGES_DIR = PROJECT_ROOT / "data" / "raw" / "val" / "images"
VAL_MASKS_DIR = PROJECT_ROOT / "data" / "raw" / "val" / "masks"

# Intermediate -- train and val patches kept in separate subfolders so the
# split stays fixed by directory.
PATCHES_DIR = PROJECT_ROOT / "data" / "patches"
TRAIN_PATCHES_DIR = PATCHES_DIR / "train"
VAL_PATCHES_DIR = PATCHES_DIR / "val"

# Outputs (project_root/models/ — already exists, parallel to src/)
OUTPUT_MODEL = PROJECT_ROOT / "models" / "unet_256px.h5"
METRICS_OUTPUT = PROJECT_ROOT / "models" / "metrics.json"

# Hyperparameters
PATCH_SIZE = 256
EPOCHS = 5
BATCH_SIZE = 2

# F1 threshold for the register step
MIN_F1 = 0


def run_step(name, cmd):
    """Run one pipeline step as a subprocess; abort the pipeline on failure."""
    logger.info("─" * 60)
    logger.info("STEP: %s", name)
    logger.info("CMD:  %s", " ".join(str(c) for c in cmd))
    logger.info("─" * 60)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        logger.error("Step '%s' failed (exit code %d)", name, result.returncode)
        sys.exit(result.returncode)


def main():
    """Run the preprocess, train, evaluate, and register pipeline steps."""
    # Ensure input, intermediate, and output directories exist so the
    # pipeline is self-sufficient regardless of run order.
    # Create the full folder structure up front so the manual validation
    # folders exist for upload even before the first run.
    for d in (
        RAW_IMAGES_DIR,
        RAW_MASKS_DIR,
        VAL_IMAGES_DIR,
        VAL_MASKS_DIR,
        TRAIN_PATCHES_DIR,
        VAL_PATCHES_DIR,
        OUTPUT_MODEL.parent,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # The validation set is curated manually; fail early (before preprocessing
    # and training) with a clear message if nobody has populated it yet.
    _img_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    val_imgs = [p for p in VAL_IMAGES_DIR.glob("*") if p.suffix.lower() in _img_exts]
    if not val_imgs:
        logger.error(
            "Validation set is empty. Add image/mask pairs (matching filename "
            "stems) to %s and %s, then rerun.",
            VAL_IMAGES_DIR,
            VAL_MASKS_DIR,
        )
        sys.exit(1)

    # ── 1. Preprocess ────────────────────────────
    # Train and val are preprocessed independently into separate patch dirs.
    run_step(
        "Preprocess (train)",
        [
            sys.executable,
            str(PREPROCESS_SCRIPT),
            "--images-dir",
            str(RAW_IMAGES_DIR),
            "--masks-dir",
            str(RAW_MASKS_DIR),
            "--output-dir",
            str(TRAIN_PATCHES_DIR),
            "--patch-size",
            str(PATCH_SIZE),
        ],
    )
    run_step(
        "Preprocess (val)",
        [
            sys.executable,
            str(PREPROCESS_SCRIPT),
            "--images-dir",
            str(VAL_IMAGES_DIR),
            "--masks-dir",
            str(VAL_MASKS_DIR),
            "--output-dir",
            str(VAL_PATCHES_DIR),
            "--patch-size",
            str(PATCH_SIZE),
        ],
    )

    # ── 2. Train ───────────────────────────────────────────────────
    run_step(
        "Train",
        [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--train-patch-dirs",
            str(TRAIN_PATCHES_DIR),
            "--val-patch-dirs",
            str(VAL_PATCHES_DIR),
            "--output-model",
            str(OUTPUT_MODEL),
            "--metrics-output",
            str(METRICS_OUTPUT),
            "--patch-size",
            str(PATCH_SIZE),
            "--epochs",
            str(EPOCHS),
            "--batch-size",
            str(BATCH_SIZE),
            "--min-f1",
            str(MIN_F1),
        ],
    )

    # ── 3. Evaluate (stub) ─────────────────────────────────────────
    logger.info(
        "STEP: Evaluate  (stub — train.py emits %s for any passing model)",
        METRICS_OUTPUT.name,
    )

    # ── 4. Register ────────────────────────────────────────────────
    # The F1 gate and registration are handled in train.py: a model is
    # saved, its metrics written, and a row added to the model DB only if
    # best_val_f1 >= MIN_F1. Selecting which registered model serves
    # predictions is a manual step in the dashboard gallery.
    logger.info(
        "STEP: Register  (handled in train.py — gate at best_val_f1 >= %.2f)",
        MIN_F1,
    )

    logger.info("Pipeline complete")


if __name__ == "__main__":
    main()
