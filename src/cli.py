"""
CLI Module for RootLens.

Provides a command-line interface for running plant root
inference without writing Python code.

Usage examples::

    # Single image prediction
    rootlens predict --image path/to/image.png

    # Specify a custom model file
    rootlens predict --image path/to/image.png --model path/to/model.h5

    # Show version
    rootlens --version
"""

import argparse
import logging
import sys
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def predict_command(args):
    """Run the full inference pipeline on a single image.

    Loads the image, loads the model, runs inference, extracts
    root features, and prints the results to the terminal.

    :param args: Parsed command-line arguments containing
        ``image`` (str) and ``model`` (str or None).
    :type args: argparse.Namespace
    """
    from .data_processing import load_image_pipeline
    from .feature_extraction import extract_root_features
    from .model import load_model_pipeline, run_pipeline

    # 1. Load image
    logger.info("Loading image: %s", args.image)
    image = load_image_pipeline(args.image)
    if image is None:
        logger.error("Could not load or process image: %s", args.image)
        sys.exit(1)

    # 2. Load model
    logger.info("Loading model …")
    model = load_model_pipeline(args.model)

    # 3. Inference
    logger.info("Running inference …")
    start = time.time()
    result = run_pipeline(model, image)
    elapsed = time.time() - start

    mask = result["mask"]
    prob_map = result["probability_map"]
    confidence = result["confidence"]

    # 4. Feature extraction
    lengths, paths, confidences = extract_root_features(mask, prob_map)

    # 5. Print results
    print("\n── RootLens Results ─────────────────────────")
    print(f"  Inference time : {elapsed:.2f}s")
    print(f"  Overall conf.  : {confidence:.4f}")
    print()
    for i, (length, conf) in enumerate(zip(lengths, confidences), 1):
        print(f"  Lane {i}  │  length {length:>6} px" f"  │  confidence {conf:.4f}")
    print("─────────────────────────────────────────────\n")

    logger.info("Inference completed successfully")


def main():
    """Entry point for the RootLens CLI.

    Parses command-line arguments and dispatches to the
    appropriate sub-command handler.
    """
    parser = argparse.ArgumentParser(
        prog="rootlens",
        description=("RootLens – Plant root segmentation & analysis CLI"),
    )
    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command")

    # ── predict sub-command ──────────────────────────────────
    pred_parser = subparsers.add_parser(
        "predict", help="Run inference on a single image"
    )
    pred_parser.add_argument(
        "--image",
        "-i",
        required=True,
        help="Path to the input image",
    )
    pred_parser.add_argument(
        "--model",
        "-m",
        default=None,
        help="Path to a custom .h5 model file",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "predict":
        predict_command(args)


if __name__ == "__main__":
    main()
