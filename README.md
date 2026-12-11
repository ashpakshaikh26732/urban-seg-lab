# Cityscapes semantic segmentation

A personal project developed in my second year, now organized as a Python codebase.
FCN, UNet and UNet++ use TensorFlow and ResNet50 encoders. The original notebooks,
outputs, historical results and checkpoint links are preserved in
[notebooks/README-original.md](notebooks/README-original.md).

```text
configs/       Model-specific JSON settings
models/        FCN, UNet and UNet++ architectures and model factory
metrics/       Mean/per-class IoU, Dice and pixel accuracy
losses/        Class-weighted cross entropy + Dice; deep supervision loss
data/          Cityscapes file pairing, label mapping and tf.data pipelines
training/      Training CLI, configuration and custom distributed loop
inference/     Checkpoint evaluation and image/video prediction
utils/         Device strategies, checkpoint loading and mask colors
tests/         Synthetic checks that do not train models
notebooks/     Original notebooks, kept unchanged for reference
```

## Setup

Use Python 3.10–3.12. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
# Optional, for video prediction:
python -m pip install -e '.[video]'
```

The code targets TensorFlow 2.18 with Keras 3.8, matching the notebook era. For TPU use, install the
compatible TensorFlow/TPU runtime in your TPU environment and set `strategy` to
`"tpu"`. `"auto"` selects available GPUs or CPU; `"cpu"` and `"gpu"` are explicit
choices. Device initialization happens only when an entry point runs.

## Dataset and configuration

Extract the downloaded Cityscapes archives into one directory:

```text
datasets/cityscapes/
├── leftImg8bit/
│   ├── train/<city>/*_leftImg8bit.png
│   └── val/<city>/*_leftImg8bit.png
└── gtFine/
    ├── train/<city>/*_gtFine_labelIds.png
    └── val/<city>/*_gtFine_labelIds.png
```

Set `data_root` in a copy of `configs/fcn.json`, `configs/unet.json` or
`configs/unet_plus_plus.json`. Paths are relative to the working directory;
absolute paths work too. Files are paired by city and sample name. Raw label IDs
are mapped to the 19 training classes; void IDs remain 255. Use `labelIds` masks,
not `labelTrainIds`, color masks or instance masks. The public test split has no
usable ground-truth labels, so evaluation defaults to validation.

Defaults retain each dedicated notebook's image resolution and learning rate.
Dimensions must be multiples of 32, and `batch_size` is the **global** batch size
across replicas. Set it to a multiple of the replica count for distributed runs.
All image paths use RGB input and ResNet50 preprocessing. `backbone_weights` is
`null` by default, so model construction does not download weights. For a future
training run from ImageNet initialization, set it to `"imagenet"`.

## Use your existing checkpoints

Evaluation and prediction restore weights and use `training=False`. They do not
create an optimizer, update weights or write checkpoints. A checkpoint argument
can be a directory containing TensorFlow checkpoint metadata, a prefix such as
`/path/to/ckpt-66`, or a Keras `.weights.h5` file.

```bash
python -m inference.predict --config configs/unet.json \
  --checkpoint /path/to/unet/ckpt-66 \
  --input /path/to/street.png --output outputs/mask.png

python -m inference.evaluate --config configs/unet.json \
  --checkpoint /path/to/unet/ckpt-66

python -m inference.predict --config configs/unet_plus_plus.json \
  --checkpoint /path/to/unet_plus_plus \
  --input /path/to/street.mp4 --output outputs/masks.mp4 --video
```

Predictions use the Cityscapes RGB palette at the original image/video dimensions.
Video output contains masks and does not preserve audio. UNet++ has five output
heads; prediction and metrics use the final head. Its loss supervises every head
at its own resolution.

The model attribute names, layers and filter sizes were retained from
`FCN.ipynb`, `Unet.ipynb` and `UNET++.ipynb`. The older combined experiments contain
different architectures, so their checkpoints may require the corresponding
original definitions. The loader also recovers list-held UNet++ convolution weights from the optimizer
references in legacy TensorFlow checkpoints, without creating optimizer slots.
New UNet++ checkpoints explicitly track those layers. Restore checks fail on
unmatched model variables rather than silently accepting missing weights. Original checkpoint files are not in
this repository, so compatibility with your actual saved files must still be
verified. Use the same architecture and input resolution as the saved run.

## Training entry point

Training runs only when explicitly invoked without `--dry-run`:

```bash
# Safe configuration check: no TensorFlow import, dataset access or training.
python -m training.train --config configs/unet.json --dry-run

# Future training, only when you want it:
python -m training.train --config configs/unet.json
python -m training.train --config configs/unet.json --resume /path/to/ckpt-66
python -m training.train --config configs/unet.json --weights /path/to/model.weights.h5
```

`--resume` restores model, optimizer and the last completed epoch from a TensorFlow
object checkpoint; `--weights` starts a new optimizer and epoch count. Keep old
checkpoint folders as restore sources and choose a new `checkpoint_dir` for new
runs. Existing runs are not overwritten by a fresh invocation. Checkpoints record
the completed epoch; resuming starts at the next epoch. Learning rate reduction
and early stopping patience counters restart when resuming.

The custom loop supports CPU, GPU and TPU strategies, AdamW, early stopping,
learning rate reduction, TensorBoard and five retained checkpoints. TensorBoard
logs live in `log_dir`; resolved settings are saved alongside them.

## Validation and migration notes

```bash
python -m unittest discover -s tests -v
python -m tests.check_models
```

These checks use synthetic data and inference only, with no training steps or
weight downloads. The model check also restores checkpoints produced by the
original notebook classes into the extracted models at a small resolution.

The refactor fixes void-label handling: notebook preprocessing replaced void
pixels with class 0, and some metrics counted those pixels inconsistently. Losses
now mask them before cross entropy and Dice; metrics share a dataset-level
confusion matrix and exclude absent classes from macro averages. Augmentation
adjusts brightness before ResNet preprocessing. Batch normalization and dropout
receive the explicit training flag. These fixes mean new evaluation scores can
differ from the historical notebook results.

The notebooks are archived byte-for-byte. No training was run during this refactor.
