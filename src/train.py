"""
Train the U-Net plant root segmentation model.

Reads patch folders produced by ``02_preprocess.py`` (read from separate
train and validation directories), builds and compiles the
U-Net, and runs ``fit()`` with early stopping and LR reduction. Saves
the trained model and a ``metrics.json`` file with the best validation
scores — the register step will use that file to decide whether
the model passes the evaluation criteria.

Usage::

    python src/train.py \\
        --train-patch-dirs data/patches/train    \\
        --val-patch-dirs   data/patches/val      \\
        --output-model   models/unet_256px.h5    \\
        --metrics-output models/metrics.json     \\
        --epochs 50 --batch-size 32
"""

import argparse
import json
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import Sequence
import mlflow

import database as db
from model import f1, simple_unet_model
from plot_metrics import plot_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data generator
# ---------------------------------------------------------------------------
class PatchGenerator(Sequence):
    """Yields batches of (image, mask) patches lazily loaded from disk."""

    def __init__(self, folders, batch_size=32, shuffle=True):
        """Store the patch folders and shuffle them for the first epoch.

        :param folders: Patch-folder paths to draw batches from.
        :type folders: list[str]
        :param batch_size: Number of patches per batch.
        :type batch_size: int
        :param shuffle: Whether to reshuffle folders after each epoch.
        :type shuffle: bool
        """
        self.folders = list(folders)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        """Return the number of full batches per epoch."""
        return len(self.folders) // self.batch_size

    def __getitem__(self, idx):
        """Load and return the ``idx``-th batch as ``(images, masks)``."""
        start = idx * self.batch_size
        batch = self.folders[start : start + self.batch_size]

        X, y = [], []
        for folder in batch:
            img = np.load(os.path.join(folder, "image.npy"))
            img = np.expand_dims(img, axis=-1).astype(np.float32)

            mask = cv2.imread(
                os.path.join(folder, "root_mask.png"),
                cv2.IMREAD_GRAYSCALE,
            )
            mask = (mask > 0).astype(np.float32)
            mask = np.expand_dims(mask, axis=-1)

            X.append(img)
            y.append(mask)

        return np.array(X), np.array(y)

    def on_epoch_end(self):
        """Reshuffle the folder order between epochs when enabled."""
        if self.shuffle:
            np.random.shuffle(self.folders)


# ---------------------------------------------------------------------------
# Folder collection -- fixed train/val split from separate patch directories
# ---------------------------------------------------------------------------
def collect_folders(train_patch_dirs, val_patch_dirs):
    """Collect patch folders from explicit, separate train and val pools.

    The train/val split is fixed by directory, not by chance: every patch
    folder under ``train_patch_dirs`` is training data and every folder under
    ``val_patch_dirs`` is validation data. Nothing is shuffled or split here.

    Because accepted predictions only ever land in the train raw pool
    (``data/raw/train/images`` + ``data/raw/train/masks``), they can never
    leak into validation, and the manually curated validation set stays
    identical from run to run. The two pools must be built from disjoint
    source images -- never place the same source image in both the train
    and val raw folders.

    :param train_patch_dirs: One or more dirs of training patch folders.
    :param val_patch_dirs: One or more dirs of validation patch folders.
    :returns: ``(train_folders, val_folders)`` lists of patch-folder paths.
    :rtype: tuple[list[str], list[str]]
    """

    def _collect(dirs):
        folders = []
        for patch_dir in dirs:
            patch_dir = Path(patch_dir)
            if not patch_dir.exists():
                logger.warning("Patch dir does not exist: %s", patch_dir)
                continue
            for sub in sorted(patch_dir.iterdir()):
                if sub.is_dir():
                    folders.append(str(sub))
        return folders

    train_folders = _collect(train_patch_dirs)
    val_folders = _collect(val_patch_dirs)

    logger.info("Training patches:   %d", len(train_folders))
    logger.info("Validation patches: %d", len(val_folders))
    return train_folders, val_folders


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def setup_gpu():
    """Enable memory growth on GPU so TF doesn't grab all of it at startup."""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            tf.config.experimental.set_memory_growth(gpus[0], True)
            logger.info("GPU detected: %s", gpus[0])
        except RuntimeError as e:
            logger.warning("Could not configure GPU: %s", e)
    else:
        logger.info("No GPU detected — training on CPU")


def _versioned_path(base_path, version):
    """Insert a ``_vN`` suffix before the extension of ``base_path``.

    ``models/unet_256px.h5`` + version 3 → ``models/unet_256px_v3.h5``.
    Used for both the model and its metrics file so the two stay paired
    under the same version number and never overwrite an earlier run.
    """
    p = Path(base_path)
    return p.with_name(f"{p.stem}_v{version}{p.suffix}")


def main(args):
    """Train the U-Net, then gate, save, and register it by validation F1.

    :param args: Parsed CLI arguments (patch dirs, output paths, epochs,
        batch size, learning rate, and the minimum F1 gate).
    :type args: argparse.Namespace
    """
    setup_gpu()

    # Start MLflow run and log parameters
    mlflow.start_run()
    mlflow.log_param("epochs", args.epochs)
    mlflow.log_param("batch_size", args.batch_size)
    mlflow.log_param("learning_rate", args.learning_rate)
    mlflow.log_param("patch_size", args.patch_size)

    # 1. collect folders -- fixed train/val split, defined purely by folder
    train_folders, val_folders = collect_folders(
        args.train_patch_dirs, args.val_patch_dirs
    )
    if not train_folders or not val_folders:
        mlflow.end_run(status="FAILED")
        raise RuntimeError(
            "Both a train and a val patch pool are required. The validation "
            "set is curated manually: add image/mask pairs under "
            "data/raw/val/ and rerun preprocessing so data/patches/val/ is "
            "non-empty."
        )

    mlflow.log_param("train_patches", len(train_folders))
    mlflow.log_param("val_patches", len(val_folders))

    # 2. build & compile model
    model = simple_unet_model(args.patch_size, args.patch_size, 1)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="binary_crossentropy",
        metrics=[f1],
    )
    model.summary(print_fn=logger.info)

    # 3. generators
    train_gen = PatchGenerator(train_folders, batch_size=args.batch_size, shuffle=True)
    val_gen = PatchGenerator(val_folders, batch_size=args.batch_size, shuffle=False)

    # 4. callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_f1",
            patience=12,
            mode="max",
            restore_best_weights=True,
        ),
        ReduceLROnPlateau(
            monitor="val_f1",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            mode="max",
        ),
    ]

    # 5. fit
    logger.info(
        "Starting training: %d epochs, batch size %d",
        args.epochs,
        args.batch_size,
    )
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # 6. Log metrics per epoch to MLflow
    hist = history.history
    for epoch in range(len(hist["loss"])):
        mlflow.log_metric("train_loss", hist["loss"][epoch], step=epoch)
        mlflow.log_metric("train_f1", hist["f1"][epoch], step=epoch)
        mlflow.log_metric("val_loss", hist["val_loss"][epoch], step=epoch)
        mlflow.log_metric("val_f1", hist["val_f1"][epoch], step=epoch)

    # 7. Best scores + MLflow (always logged — tracking is independent of
    #    whether the model clears the gate).
    best_val_f1 = float(max(history.history["val_f1"]))
    best_val_loss = float(min(history.history["val_loss"]))
    mlflow.log_metric("best_val_f1", best_val_f1)
    mlflow.log_metric("best_val_loss", best_val_loss)

    print(f"\n  Best validation F1:   {best_val_f1:.4f}")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Minimum F1 to save:   {args.min_f1:.4f}\n")

    # 8. Gate — a model is saved/registered only if it meets the minimum F1.
    #    If it fails, neither the model nor its metrics.json is written, and
    #    nothing is added to the registry.
    if best_val_f1 < args.min_f1:
        logger.warning(
            "Best val F1 %.4f < minimum %.4f — model NOT saved, "
            "metrics NOT saved, nothing registered.",
            best_val_f1,
            args.min_f1,
        )
        mlflow.set_tag("registered", "false")
        mlflow.set_tag("reject_reason", "below_min_f1")
        mlflow.end_run()
        return

    # 9. Passed the gate → version, then save every artifact for this
    #    version into its own directory (models/<model_name>/) without
    #    overwriting earlier runs, and register in the model DB.
    version = db.next_model_version()
    # e.g. "unet_256px_v3"
    model_name = _versioned_path(args.output_model, version).stem

    # Per-version directory next to the default model, e.g.
    # models/unet_256px_v3/ holding the .h5, metrics .json, and curves PNG.
    model_dir = Path(args.output_model).parent / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    # File names keep the original extensions and the _vN suffix and live
    # inside model_dir.
    model_path = model_dir / f"{model_name}{Path(args.output_model).suffix}"
    metrics_path = model_dir / _versioned_path(args.metrics_output, version).name

    model.save(str(model_path))
    logger.info("Model saved to %s", model_path)

    metrics = {
        "model_name": model_name,
        "version": version,
        "best_val_f1": best_val_f1,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history.history["loss"]),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to %s", metrics_path)

    # Learning curves → a single image alongside the model + metrics in
    # model_dir, titled with the model name, from the metrics file just
    # written.
    chart_path = plot_metrics(
        metrics_path,
        output_path=model_dir / "learning_curves.png",
        name=model_name,
    )

    # Register in the model DB (inactive — selection is manual in the UI).
    model_id = db.register_model(
        name=model_name,
        model_path=str(model_path),
        version=version,
        best_f1=best_val_f1,
    )
    logger.info(
        "Registered '%s' (id=%d, v%d) — select it in the dashboard to use it.",
        model_name,
        model_id,
        version,
    )

    # MLflow artifacts + registry metadata.
    mlflow.set_tag("registered", "true")
    mlflow.log_param("model_version", version)
    mlflow.log_param("model_name", model_name)
    mlflow.log_artifact(str(model_path))
    mlflow.log_artifact(str(metrics_path))
    mlflow.log_artifact(str(chart_path), artifact_path="learning_curves")
    mlflow.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-patch-dirs",
        nargs="+",
        required=True,
        help="One or more dirs of training patch folders",
    )
    parser.add_argument(
        "--val-patch-dirs",
        nargs="+",
        required=True,
        help="One or more dirs of validation patch folders "
        "(the static, manually curated set)",
    )
    parser.add_argument("--output-model", required=True)
    parser.add_argument("--metrics-output", required=True)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--min-f1",
        type=float,
        default=0.75,
        help="Minimum best val F1 required to save & register "
        "the model. Below this, nothing is saved.",
    )
    main(parser.parse_args())
