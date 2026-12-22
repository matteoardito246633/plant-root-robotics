# RootLens: Plant Root Segmentation for Robotic Inoculation

RootLens finds plant roots in petri dish images and measures them. It uses a U-Net to segment the roots, then traces the primary root of each seedling and reports its length, its path, and the position of its tip. The tip coordinates are what a liquid-handling robot needs to inoculate each root.

```
raw dish image ─► crop & pad ─► U-Net (256×256 patches) ─► root mask
                                                              │
               root length · tip (x, y) · confidence  ◄── skeleton + path tracing (5 lanes)
```

<p align="center">
  <img src="plant%20capture.png" alt="Raw petri dish with five seedlings" width="45%">
  <img src="plant%20segm.png" alt="Predicted root mask for the same dish" width="45%">
</p>

<p align="center"><em>Left: a raw dish holding five seedlings. Right: the U-Net output for the same dish, with each root separated into its own lane.</em></p>

## How it works

1. **Dish detection.** Otsu thresholding plus a largest-contour search find the dish. The image is cropped to a square around it and padded so each side is a multiple of 256 px.
2. **Segmentation.** The image is cut into 256×256 patches and each patch goes through a small U-Net (3 encoder and 3 decoder blocks, about 1.9M parameters, sigmoid output). The predictions are stitched back together and thresholded at 0.5.
3. **Clean-up.** The dish rim at the borders is blanked out. Blobs that are small (under 100 px) or flat and wide are removed.
4. **Feature extraction.** The mask is split into 5 vertical lanes, one per seedling. Components that cross a lane border are merged into the plant they belong to. Each plant is skeletonised, and the path from the crown (the topmost skeleton pixel) to the furthest tip, favouring downward tips, is traced by BFS. Each lane gets a root length in px, a path, a tip coordinate and a mean-probability confidence score.

## Robot simulation

The tip coordinates are what the pipeline exists to produce. This is a PyBullet simulation of a liquid-handling arm using them, moving to each root tip in turn and marking the inoculation point.

<p align="center">
  <img src="demo/simulation_recording.gif" alt="Simulated liquid-handling arm inoculating each root tip" width="60%">
</p>

## Repository layout

```
src/
  __init__.py            package exports
  data_processing.py     dish detection, crop/pad, patchify, mask back-mapping
  model.py               U-Net definition, model loading, patch-based inference
  feature_extraction.py  per-lane root length / path / tip / confidence
  evaluation.py          annotated visualisation of results
  cli.py                 `rootlens predict` command
  database.py            SQLite store (images, predictions, features, model registry, request log)
  monitoring.py          error-rate summary + PSI drift detection
  02_preprocess.py       raw image/mask pairs → 256 px training patches
  train.py               training + F1 gate + versioned save + MLflow logging
  plot_metrics.py        learning curves from a metrics.json
  run_pipeline.py        preprocess → train → (evaluate) → register
models/                  trained .h5 files (one subfolder per version)
data/
  raw/{train,val}/{images,masks}/
  patches/{train,val}/
notebooks/
  petridishextract.ipynb   dish-cropping prototype
  task5_training.ipynb     original model training run
  task_8.ipynb             original Kaggle root-length submission
plant capture.png        README figure: raw dish
plant segm.png           README figure: predicted mask
```

## Setup

```bash
pip install tensorflow opencv-python numpy scipy scikit-image patchify matplotlib mlflow
```

Put the default model at `models/Matteo_246633_unet_model_256px.h5`. `model.py` looks for it there.

## Usage

**Predict on one image:**

```bash
python -m src.cli predict --image path/to/dish.png
python -m src.cli predict --image path/to/dish.png --model models/unet_256px_v2/unet_256px_v2.h5
```

This prints the inference time, the overall confidence, and the root length and confidence for each of the 5 lanes.

**Retrain:**

1. Put image/mask pairs with matching filenames in `data/raw/train/` and `data/raw/val/`.
2. Run:

   ```bash
   python src/run_pipeline.py
   ```

Before you run it, set `EPOCHS`, `BATCH_SIZE` and `MIN_F1` at the top of `run_pipeline.py`. The defaults (5 epochs, batch size 2, `MIN_F1 = 0`) are smoke-test values. A model is saved and registered only if its best validation F1 reaches `MIN_F1`. Each saved version gets its own folder, `models/unet_256px_vN/`, containing the `.h5` file, `metrics_vN.json` and `learning_curves.png`. New models are registered as inactive, so to serve one you activate it yourself (`database.set_active_model`).

## Results

The reference model was trained on about 304k patches from the Y2B_23, Y2B_24 and Y2B_25 datasets and validated on 22k held-out patches. It used Adam with a learning rate of 3e-4, binary cross-entropy loss, early stopping on validation F1, and 50 epochs on one L40S GPU.

| Metric | Best value |
|---|---|
| Validation F1 | 0.956 |
| Validation loss | 0.00082 |

## Known limitations

- `feature_extraction.py` uses fixed lane dividers at x = 650, 1150, 1650 and 2150 px. These assume the standard 5-seedling dish at the usual resolution, so they need adjusting for other layouts or sizes.
- The border blackout values in `model.predict` (105 / 50 / 25 px) were tuned for the training images.
- Lengths are in pixels. 
- The evaluate step in `run_pipeline.py` is a stub. Gating happens inside `train.py`.
