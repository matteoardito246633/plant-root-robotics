"""
Plot learning curves from a RootLens ``metrics.json`` file.

Loads a metrics file written by ``train.py`` (which embeds the per-epoch
training ``history``) and renders the loss and F1 curves side by side in a
single image, titled with the model's name. Decoupled from training, so it
can be run any time on any saved metrics file.

Usage::

    # Title taken from the metrics file's ``model_name`` (or the filename)
    python src/plot_metrics.py --metrics models/metrics_v3.json

    # Explicit output path and title
    python src/plot_metrics.py \\
        --metrics models/metrics_v3.json \\
        --output  models/unet_256px_v3/learning_curves.png \\
        --name    unet_256px_v3
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Headless backend: no display needed to write a PNG.

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)

logger = logging.getLogger(__name__)

REQUIRED_KEYS = ("loss", "val_loss", "f1", "val_f1")


def _resolve_name(metrics, metrics_path, name):
    """Pick the title: explicit ``name``, then ``model_name``, then stem."""
    if name:
        return name
    if isinstance(metrics, dict) and metrics.get("model_name"):
        return metrics["model_name"]
    return Path(metrics_path).stem


def plot_metrics(metrics_path, output_path=None, name=None):
    """Render the loss and F1 learning curves into a single titled image.

    :param metrics_path: Path to a ``metrics.json`` containing a ``history``
        block (or a bare history dict).
    :type metrics_path: str or pathlib.Path
    :param output_path: Where to write the PNG. Defaults to
        ``<metrics dir>/<name>.png``.
    :type output_path: str or pathlib.Path or None
    :param name: Title for the figure (the model's name). If omitted, taken
        from the metrics file's ``model_name`` field, else the file stem.
    :type name: str or None
    :returns: The path the image was written to.
    :rtype: pathlib.Path
    :raises KeyError: If the history is missing any required curve.
    """
    metrics_path = Path(metrics_path)
    with open(metrics_path) as f:
        metrics = json.load(f)

    # Accept either a full metrics.json (with a "history" block) or a bare
    # history dict.
    history = metrics.get("history", metrics) if isinstance(metrics, dict) else metrics

    missing = [k for k in REQUIRED_KEYS if k not in history]
    if missing:
        raise KeyError(f"{metrics_path} is missing history keys: {missing}")

    title = _resolve_name(metrics, metrics_path, name)
    epochs = np.arange(1, len(history["loss"]) + 1)
    xticks = np.arange(1, len(epochs) + 1, 3)

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss
    ax_loss.plot(epochs, history["loss"], label="train_loss")
    ax_loss.plot(epochs, history["val_loss"], label="val_loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (binary_crossentropy)")
    ax_loss.set_xticks(xticks)
    ax_loss.set_title("Loss")
    ax_loss.legend()

    # F1
    ax_f1.plot(epochs, history["f1"], label="train_f1")
    ax_f1.plot(epochs, history["val_f1"], label="val_f1")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("F1")
    ax_f1.set_xticks(xticks)
    ax_f1.set_title("F1")
    ax_f1.legend()

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout()

    if output_path is None:
        output_path = metrics_path.parent / f"{title}.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=120)
    plt.close(fig)

    logger.info("Wrote learning curves to %s", output_path)
    return output_path


def main():
    """Parse CLI arguments and render learning curves to a PNG."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--metrics", required=True, help="Path to a metrics.json file")
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path (default: <metrics dir>/<name>.png)",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="Title / model name (default: metrics model_name or filename)",
    )
    args = parser.parse_args()

    out = plot_metrics(args.metrics, output_path=args.output, name=args.name)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
