# CSMA-Net

Cross-Granularity Semantic Association and Motion-Aware Network for highway
video anomaly detection.

## Included

- Frozen CLIP visual and text encoders and multi-level visual features.
- Global-guided local attention and patch-phrase matching.
- Optical-flow and patch-trajectory behavior representations.
- Feature fusion, temporal attention, and event prediction.
- Frame loading, model utilities, and a standalone inference entry point.

This is a model-source and inference release, not a complete training reproduction
package. The working project's trainer currently depends on recovered Python 3.10
bytecode; that bytecode and its wrapper are deliberately excluded. Training-loop
source must be restored before a full training release can be provided.

Datasets, annotations, pretrained weights, baseline implementations, experiment
scripts, evaluation runs, manuscript files, and local caches are not included.
No benchmark scores or exact-reproduction claims are made for this package.

## Setup

Use Python 3.10 or later in a dedicated environment. Install a PyTorch build
appropriate for your device, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The first model construction downloads `openai/clip-vit-base-patch16` from Hugging
Face unless its files are already cached. The CLIP model has its own license and
distribution terms. The requirements file lists dependencies, not a locked
environment.

## Inference

Place one video's JPG, JPEG, or PNG frames in a directory with zero-padded,
chronologically ordered filenames. Run from the repository root:

```bash
python infer.py --frame_dir /path/to/frames --config configs/inference.yaml --checkpoint /path/to/trusted_checkpoint.pt --output_dir outputs/demo
```

Only load trusted checkpoints: the existing model loader uses PyTorch
serialization. A compatible trained checkpoint is required for meaningful
predictions from the trainable heads. Running without a checkpoint initializes
these heads randomly and does not reproduce the paper's results.

The output directory contains frame scores (`result.csv`), candidate intervals
(`candidate_segments.csv`), event predictions (`event_results.csv`), and optional
local-response images (`vis/`). This implementation's local responses are patch
attention regions, not object-detection boxes.

`configs/inference.yaml` is a flattened model configuration. Training history,
local annotation paths, checkpoint paths, calibration runs, and experimental
variants are excluded. Thresholds and other inference attributes stored in a
checkpoint can override configuration values during checkpoint loading.

## Data and weights

The [HEVAD dataset repository](https://github.com/qiang1213/HEVAD) provides event
annotations, fixed train/validation/test splits, frame metadata, and the Baidu
Netdisk download entry for the 200-video release. Images are hosted separately
and are not included in this code repository.

Trained weights are not distributed in this source-only release.
