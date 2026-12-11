"""Tiny synthetic inference checks; no optimizer updates and no downloaded weights."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf

from data.pipeline import build_dataset, map_labels
from inference.predict import predict_image
from losses import DeepSupervisionLoss, SemanticSegmentationLoss
from metrics import SegmentationMetrics
from utils.checkpoints import restore_model


class PipelineTests(unittest.TestCase):
    """Tests for label mapping and the tf.data input pipeline."""

    def test_mapping_handles_void_255(self):
        """`map_labels` maps raw label ids to train ids and keeps void (255) as 255."""
        actual = map_labels(tf.constant([0, 7, 8, 33, 255], tf.int32))
        np.testing.assert_array_equal(actual, [255, 0, 1, 18, 255])

    def test_png_pipeline_keeps_void_and_preprocesses_rgb(self):
        """`build_dataset` resizes PNG pairs, applies the expected RGB preprocessing to
        the image and preserves mapped and void labels.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "leftImg8bit/val/city/city_000_001_leftImg8bit.png"
            label = root / "gtFine/val/city/city_000_001_gtFine_labelIds.png"
            for path in (image, label):
                path.parent.mkdir(parents=True)
            tf.io.write_file(
                str(image),
                tf.io.encode_png(tf.constant([[[255, 0, 0], [255, 0, 0]]], tf.uint8)),
            )
            tf.io.write_file(
                str(label), tf.io.encode_png(tf.constant([[[7], [255]]], tf.uint8))
            )
            images, labels = next(iter(build_dataset(root, "val", (32, 64), 1)))
            self.assertEqual(images.shape, (1, 32, 64, 3))
            np.testing.assert_allclose(
                images[0, 0, 0], [-103.939, -116.779, 131.32], atol=1e-3
            )
            self.assertEqual(int(labels[0, 0, 0, 0]), 0)
            self.assertEqual(int(labels[0, 0, -1, 0]), 255)


class LossAndMetricTests(unittest.TestCase):
    """Tests for the segmentation losses and metrics."""

    def test_confusion_scores_exclude_void_and_reset(self):
        """`SegmentationMetrics` ignores void pixels when computing IoU, Dice and pixel
        accuracy, and `reset_state` clears them.
        """
        metric = SegmentationMetrics(n_classes=2)
        labels = tf.constant([[[[0], [1]], [[1], [255]]]])
        prediction = tf.one_hot([[[0, 0], [1, 1]]], 2)
        metric.update_state(labels, prediction)
        result = metric.result()
        np.testing.assert_allclose(result["per_class_iou"], [0.5, 0.5])
        np.testing.assert_allclose(result["per_class_dice"], [2 / 3, 2 / 3])
        self.assertAlmostEqual(float(result["pixel_accuracy"]), 2 / 3, places=6)
        metric.reset_state()
        self.assertEqual(float(metric.result()["pixel_accuracy"]), 0)

    def test_losses_ignore_void_at_all_scales(self):
        """Losses are unaffected by predictions at void pixels, are zero for all-void
        labels, and `DeepSupervisionLoss` handles heads of different resolution.
        """
        labels = tf.constant([[[[0], [255]], [[1], [255]]]])
        probabilities = tf.nn.softmax(tf.ones((1, 2, 2, 19)), axis=-1)
        changed = tf.tensor_scatter_nd_update(
            probabilities, [[0, 0, 1], [0, 1, 1]], tf.one_hot([3, 4], 19)
        )
        loss = SemanticSegmentationLoss()
        np.testing.assert_allclose(loss(labels, probabilities), loss(labels, changed))
        void = tf.fill((1, 2, 2, 1), 255)
        np.testing.assert_allclose(loss(void, probabilities), [0.0], atol=1e-6)
        deep = DeepSupervisionLoss()
        heads = [tf.ones((1, 1, 1, 19)) / 19, probabilities]
        self.assertTrue(np.isfinite(deep.compute_per_sample(labels, heads)).all())
        np.testing.assert_allclose(deep.compute_per_sample(void, heads), [0.0])

    def test_metrics_aggregate_across_batches(self):
        """`SegmentationMetrics` accumulates its confusion counts over multiple
        `update_state` calls.
        """
        metric = SegmentationMetrics(n_classes=2)
        metric.update_state(tf.constant([[[0]]]), tf.one_hot([[[0]]], 2))
        metric.update_state(tf.constant([[[1, 1]]]), tf.one_hot([[[0, 1]]], 2))
        self.assertAlmostEqual(
            float(metric.result()["pixel_accuracy"]), 2 / 3, places=6
        )


class CheckpointAndPredictionTests(unittest.TestCase):
    """Tests for checkpoint restoration and single-image prediction."""

    def test_legacy_list_held_layers_restore_via_optimizer_references(self):
        """`restore_model` restores a legacy list-of-layers checkpoint into the modern
        block via optimizer references, fails on a checkpoint without optimizer
        state, and does not change optimizer iterations.
        """
        from models.unet_plus_plus import Unet_plus_plus_convolutional_block

        class LegacyBlock(tf.keras.Model):
            """Stand-in for the archived notebook block that held its conv layers in a
            Python list.
            """

            def __init__(self):
                """Create two 4-filter 3x3 same-padded ReLU Conv2D layers in
                `conv_layers`.
                """
                super().__init__()
                self.conv_layers = [
                    tf.keras.layers.Conv2D(4, 3, padding="same", activation="relu")
                    for _ in range(2)
                ]

            def call(self, inputs):
                """Apply each convolution in sequence.

                Args:
                    inputs: Input feature tensor of shape (batch, height, width, channels).

                Returns:
                    The output of the last convolution.
                """
                for layer in self.conv_layers:
                    inputs = layer(inputs)
                return inputs

        inputs = tf.ones((1, 4, 4, 3))
        original = LegacyBlock()
        expected = original(inputs).numpy()
        optimizer = tf.keras.optimizers.AdamW()
        optimizer.build(original.trainable_variables)
        with tempfile.TemporaryDirectory() as directory:
            complete = tf.train.Checkpoint(model=original, optimizer=optimizer).save(
                str(Path(directory) / "complete")
            )
            modern = Unet_plus_plus_convolutional_block(4, "test")
            modern(inputs)
            restore_model(modern, complete)
            np.testing.assert_allclose(modern(inputs), expected, atol=1e-6)
            incomplete = tf.train.Checkpoint(model=original).save(
                str(Path(directory) / "incomplete")
            )
            with self.assertRaises(AssertionError):
                restore_model(modern, incomplete)
        self.assertEqual(int(optimizer.iterations), 0)

    def test_checkpoint_restore_and_png_prediction(self):
        """`restore_model` recovers saved weights and `predict_image` writes a PNG with
        the original image size.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input((32, 32, 3)),
                    tf.keras.layers.Conv2D(19, 1, activation="softmax"),
                ]
            )
            expected = [variable.numpy().copy() for variable in model.weights]
            checkpoint = tf.train.Checkpoint(model=model).save(str(root / "ckpt"))
            for variable in model.weights:
                variable.assign(tf.zeros_like(variable))
            restore_model(model, checkpoint)
            for variable, value in zip(model.weights, expected):
                np.testing.assert_array_equal(variable.numpy(), value)
            source, output = root / "input.png", root / "output.png"
            tf.io.write_file(
                str(source), tf.io.encode_png(tf.zeros((10, 20, 3), tf.uint8))
            )
            predict_image(model, source, output, (32, 32))
            result = tf.io.decode_png(tf.io.read_file(str(output)), channels=3)
            self.assertEqual(result.shape, (10, 20, 3))


class TrainerIntegrationTests(unittest.TestCase):
    """Integration tests for `Trainer` using a tiny model and dataset."""

    def test_validation_and_resume_without_weight_updates(self):
        """`Trainer` runs a validation step and resumes from a checkpoint without
        changing weights or optimizer iterations, and without creating output
        directories.
        """
        from training.config import TrainingConfig
        from training.trainer import Trainer

        def tiny_model(*args, **kwargs):
            """Return a single-layer softmax Conv2D model, ignoring all arguments.

            Used to patch `training.trainer.build_model`.

            Args:
                *args: Ignored.
                **kwargs: Ignored.

            Returns:
                A `tf.keras.Sequential` model mapping (32, 32, 3) inputs to 19 classes.
            """
            return tf.keras.Sequential(
                [
                    tf.keras.layers.Input((32, 32, 3)),
                    tf.keras.layers.Conv2D(19, 1, activation="softmax"),
                ]
            )

        dataset = tf.data.Dataset.from_tensors(
            (tf.zeros((1, 32, 32, 3)), tf.zeros((1, 32, 32, 1), tf.int32))
        )
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig(
                image_height=32,
                image_width=32,
                strategy="cpu",
                checkpoint_dir=f"{directory}/checkpoints",
                log_dir=f"{directory}/logs",
            )
            with (
                patch("training.trainer.build_model", side_effect=tiny_model),
                patch("training.trainer.build_dataset", return_value=dataset),
            ):
                trainer = Trainer(config)
                before = [variable.numpy().copy() for variable in trainer.model.weights]
                trainer._val_step(next(iter(trainer.val_data)))
                self.assertTrue(np.isfinite(float(trainer.val_loss.result())))
                self.assertEqual(int(trainer.optimizer.iterations), 0)
                for variable, value in zip(trainer.model.weights, before):
                    np.testing.assert_array_equal(variable, value)
                self.assertFalse(Path(config.checkpoint_dir).exists())
                self.assertFalse(Path(config.log_dir).exists())
                checkpoint = trainer.checkpoint.save(f"{directory}/state")
                restored = Trainer(config, resume=checkpoint)
                self.assertEqual(int(restored.optimizer.iterations), 0)
                for variable, value in zip(restored.model.weights, before):
                    np.testing.assert_array_equal(variable, value)


if __name__ == "__main__":
    unittest.main()
