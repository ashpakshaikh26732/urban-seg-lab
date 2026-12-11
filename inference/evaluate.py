"""Evaluate a saved checkpoint with no gradient updates or checkpoint writes."""

import argparse
import json

from training.config import TrainingConfig


def evaluate(config, checkpoint, split="val"):
    """Evaluate a checkpoint on a dataset split.

    Args:
        config: TrainingConfig with data_root, image_size, batch_size, model
            and input_shape.
        checkpoint: Checkpoint directory, prefix or .weights.h5 path.
        split: Dataset split name, "train" or "val".

    Returns:
        Dict of JSON-serializable SegmentationMetrics results (lists/floats)
        plus "loss", the mean per-sample loss over the split. The loss is
        DeepSupervisionLoss for "unet_plus_plus", otherwise
        SemanticSegmentationLoss.
    """
    import tensorflow as tf

    from data.pipeline import build_dataset
    from losses import DeepSupervisionLoss, SemanticSegmentationLoss
    from metrics import SegmentationMetrics

    from .runtime import final_prediction, load_model

    dataset = build_dataset(
        config.data_root, split, config.image_size, config.batch_size
    )
    model = load_model(config, checkpoint)
    metrics = SegmentationMetrics()
    loss = (
        DeepSupervisionLoss()
        if config.model == "unet_plus_plus"
        else SemanticSegmentationLoss()
    )
    mean_loss = tf.keras.metrics.Mean()
    for images, labels in dataset:
        outputs = model(images, training=False)
        mean_loss.update_state(loss.compute_per_sample(labels, outputs))
        metrics.update_state(labels, final_prediction(outputs))
    result = {name: value.numpy().tolist() for name, value in metrics.result().items()}
    result["loss"] = float(mean_loss.result())
    return result


def main(argv=None):
    """CLI entry point: evaluate a checkpoint and print results as JSON.

    Args:
        argv: Optional argument list; defaults to sys.argv[1:].
    """
    parser = argparse.ArgumentParser(description="Evaluate a Cityscapes checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    args = parser.parse_args(argv)
    config = TrainingConfig.load(args.config)
    print(json.dumps(evaluate(config, args.checkpoint, args.split), indent=2))


if __name__ == "__main__":
    main()
