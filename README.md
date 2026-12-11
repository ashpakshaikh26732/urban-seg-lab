# UrbanSegLab

**An evolving lab for urban scene segmentation, modern vision models, and learning through experiments.**

This project started in my second year with FCN, UNet, and UNet++ notebooks on
Cityscapes. I’m returning to it with a new goal: build a codebase where I can
explore better models, understand what changes their behavior, and document what
I learn. The original experiments are the starting point for that work.

The current implementation provides modular TensorFlow baselines. Next comes
experimentation with DINOv3 and other modern approaches, backed by comparable
evaluations and clear experiment notes.

[Quick start](#quick-start) · [Models](#models) · [Prediction](#predict-from-a-checkpoint) ·
[Evaluation](#evaluate) · [Training](#train) · [Roadmap](#roadmap)

## What’s here

- **Three baselines:** FCN, UNet, and UNet++ with ResNet50 encoders.
- **Shared data pipeline:** Cityscapes file pairing, augmentation, and 19-class label mapping.
- **Separate modules:** architectures, losses, metrics, training, and inference.
- **Checkpoint workflows:** restore existing weights, evaluate, or predict image and video masks.
- **Custom training loop:** AdamW, distribution strategies, deep supervision, and TensorBoard.
- **Preserved history:** all six original notebooks, their outputs, and the original project README.

**Current status:** the notebook-to-module refactor is complete. DINOv3 integration
and new experiments are planned; they are not implemented yet. No new training
or benchmark run was performed as part of the refactor.

## Models

| Model | Encoder | Loss | Default input (H × W) | Configuration |
| --- | --- | --- | --- | --- |
| FCN | ResNet50 | Weighted cross entropy + Dice | 768 × 1536 | [fcn.json](configs/fcn.json) |
| UNet | ResNet50 | Weighted cross entropy + Dice | 640 × 1280 | [unet.json](configs/unet.json) |
| UNet++ | ResNet50 | Cross entropy across five supervision heads | 384 × 768 | [unet_plus_plus.json](configs/unet_plus_plus.json) |

UNet++ uses its final output head for prediction and metrics. During training,
each head is supervised at its own resolution.

## Quick start

Use **Python 3.10–3.12**. The current baselines target **TensorFlow 2.18** and
**Keras 3.8**. Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# Inspect a configuration without importing TensorFlow or starting training.
python -m training.train --config configs/unet.json --dry-run
```

For video prediction, install the optional OpenCV dependency:

```bash
python -m pip install -e '.[video]'
```

Model construction does not download weights by default. To run prediction,
you’ll need a compatible saved checkpoint; to evaluate or train, you’ll also
need the dataset.

## Prepare Cityscapes

Extract your Cityscapes image and fine-annotation archives into a shared root:

```text
datasets/cityscapes/
├── leftImg8bit/
│   ├── train/<city>/*_leftImg8bit.png
│   └── val/<city>/*_leftImg8bit.png
└── gtFine/
    ├── train/<city>/*_gtFine_labelIds.png
    └── val/<city>/*_gtFine_labelIds.png
```

Set `data_root` in your chosen JSON configuration. Use the raw `labelIds` masks;
`labelTrainIds`, color masks, and instance masks have different encodings. The
pipeline pairs images and labels by city and sample name, maps raw IDs to the
19 training classes, and preserves void pixels as `255`.

Evaluation defaults to `val`. The public test split does not provide usable
ground-truth labels for this local evaluation pipeline. Dataset files and
checkpoint files are not bundled with the repository.

## Predict from a checkpoint

### Image

```bash
python -m inference.predict \
  --config configs/unet.json \
  --checkpoint /path/to/unet/ckpt-66 \
  --input /path/to/street.png \
  --output outputs/mask.png
```

### Video

```bash
python -m inference.predict \
  --config configs/unet_plus_plus.json \
  --checkpoint /path/to/unet_plus_plus \
  --input /path/to/street.mp4 \
  --output outputs/masks.mp4 \
  --video
```

Outputs use the Cityscapes RGB palette at the original image or video dimensions.
The output video contains segmentation masks and does not preserve audio.

Prediction and evaluation use `training=False`; they do not update weights or
write checkpoints. Accepted checkpoint inputs are a TensorFlow checkpoint
directory, a checkpoint prefix such as `ckpt-66`, or a Keras `.weights.h5` file.
See [checkpoint compatibility](#checkpoint-compatibility) for legacy runs.

## Evaluate

```bash
python -m inference.evaluate \
  --config configs/unet.json \
  --checkpoint /path/to/unet/ckpt-66
```

The command prints JSON containing loss, mean IoU, per-class IoU, mean Dice,
per-class Dice, and pixel accuracy. Per-class arrays follow the order in
[data/labels.py](data/labels.py).

Metrics accumulate a confusion matrix across the dataset. Void pixels are
excluded, and classes absent from both labels and predictions are excluded from
macro averages. All input paths share RGB input and ResNet50 preprocessing.

## Configure an experiment

Start with one of the files in [configs/](configs/). Paths are resolved relative
to the working directory; absolute paths work too.

| Setting | Purpose |
| --- | --- |
| `model` | `fcn`, `unet`, or `unet_plus_plus` |
| `data_root` | Directory containing `leftImg8bit/` and `gtFine/` |
| `image_height`, `image_width` | Input dimensions; multiples of 32 |
| `batch_size` | Global batch size across all replicas |
| `epochs`, `learning_rate`, `weight_decay` | Training settings |
| `checkpoint_dir`, `log_dir` | Checkpoint and TensorBoard output directories |
| `backbone_weights` | `null` for no download, or `"imagenet"` for pretrained initialization |
| `strategy` | `auto`, `cpu`, `gpu`, or `tpu` |
| `augment`, `seed` | Training augmentation and random seed |

Defaults retain the dedicated notebooks’ input resolutions and learning rates.
For distributed training, choose a global batch size divisible by the replica
count. `auto` selects available GPUs or falls back to CPU. TPU initialization is
explicit: set `strategy` to `"tpu"` and use a compatible TensorFlow/TPU runtime.

## Train

Training begins only when the training command is run **without `--dry-run`**.
Choose output directories for the new experiment before starting.

```bash
# Start an experiment.
python -m training.train --config configs/unet.json

# Resume model, optimizer, and completed epoch from a TensorFlow checkpoint.
python -m training.train --config configs/unet.json \
  --resume /path/to/unet/ckpt-66

# Initialize weights with a fresh optimizer and epoch count.
python -m training.train --config configs/unet.json \
  --weights /path/to/model.weights.h5
```

The custom loop includes early stopping, learning rate reduction, TensorBoard
logging, and retention of the five most recent checkpoints. Resuming starts at
the next epoch; early stopping and learning rate patience counters restart.
Keep existing checkpoints as restore sources and use a new `checkpoint_dir`
for a new experiment.

Resolved configuration is saved in `log_dir/config.json`. To inspect logs using
the default directory layout:

```bash
tensorboard --logdir runs
```

## Project structure

```text
.
├── configs/       # Model-specific experiment settings
├── data/          # File discovery, class definitions, and tf.data pipelines
├── models/        # FCN, UNet, UNet++, and model factory
├── losses/        # Masked segmentation and deep supervision losses
├── metrics/       # Dataset-level IoU, Dice, and pixel accuracy
├── training/      # Configuration, CLI, and custom distributed loop
├── inference/     # Checkpoint evaluation and image/video prediction
├── utils/         # Device strategies, checkpoint loading, and visualization
├── tests/         # Synthetic checks and notebook checkpoint migration checks
└── notebooks/     # Original notebooks and archived project documentation
```

## Validation

```bash
python -m unittest discover -s tests -v
python -m tests.check_models
```

The checks cover configuration, file pairing, label mapping, preprocessing,
losses, metrics, prediction, and checkpoint restoration. The model migration
check builds the original notebook classes at a small resolution, saves
synthetic checkpoints, and compares predictions after restoration into the
refactored models. These checks run inference and validation without training
steps, optimizer updates, or pretrained weight downloads.

### Checkpoint compatibility

Architectures retain the layers, filter sizes, and existing model attribute
names from the dedicated `FCN.ipynb`, `Unet.ipynb`, and `UNET++.ipynb` notebooks.
The legacy loader also recovers list-held UNet++ convolution weights from
optimizer references without allocating optimizer slots. New UNet++ checkpoints
explicitly track those layers.

Use the architecture and input resolution associated with your saved run.
Some older combined notebooks define different architectures and may require
their original definitions. Restoration checks reject unmatched model variables.
Migration checks use synthetic checkpoints; compatibility with the actual
historical checkpoint files still needs verification.

### Comparing historical results

The refactor corrects void-label handling: the notebooks replaced ignored pixels
with class 0, and some metrics treated those pixels inconsistently. Losses now
mask void pixels, metrics share a dataset-level confusion matrix, augmentation
adjusts brightness before ResNet preprocessing, and batch normalization and
dropout receive an explicit training flag.

These changes can affect scores. Historical notebook results are preserved as
experiment history and should be re-evaluated before comparison with new runs.

## Roadmap

- [x] Move notebook pipelines into connected Python modules.
- [x] Add shared preprocessing, losses, and metrics.
- [x] Add explicit training, evaluation, and prediction entry points.
- [x] Check migration against the original notebook architectures.
- [ ] Verify the historical checkpoints and establish fresh baseline evaluations.
- [ ] Explore DINOv3 integration for semantic segmentation.
- [ ] Experiment with additional encoders and segmentation heads.
- [ ] Record experiment settings, ablations, qualitative outputs, and learning notes.
- [ ] Publish comparable benchmarks as experiments are completed.

## Origins and archived work

All six notebooks are preserved unchanged in [notebooks/](notebooks/). The
[original project README](notebooks/README-original.md) contains the historical
results, sample predictions, output video links, and checkpoint links.

Built and maintained by [Ashpak Shaikh](https://github.com/ashpakshaikh26732).
