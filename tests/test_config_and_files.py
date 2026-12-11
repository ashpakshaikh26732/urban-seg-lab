"""Tests for training configuration validation and Cityscapes file pairing."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data.cityscapes import discover_pairs
from training.config import TrainingConfig


class ConfigurationTests(unittest.TestCase):
    """Tests for loading and validating `TrainingConfig`."""

    def test_all_example_configs(self):
        """Every JSON file in `configs/` loads, is named after its model and has 3 input
        channels.
        """
        for path in Path("configs").glob("*.json"):
            config = TrainingConfig.load(path)
            self.assertEqual(config.model, path.stem)
            self.assertEqual(config.input_shape[-1], 3)

    def test_invalid_values_are_rejected(self):
        """Invalid model, size, batch size, epochs, strategy or learning rate raises
        ValueError.
        """
        for values in (
            {"model": "bad"},
            {"image_height": 33},
            {"batch_size": 0},
            {"epochs": -1},
            {"strategy": "bad"},
            {"learning_rate": 0},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainingConfig(**values)

    def test_unknown_field_is_rejected(self):
        """A config file containing an unknown field raises ValueError mentioning
        "Unknown".
        """
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"batch_szie": 1}))
            with self.assertRaisesRegex(ValueError, "Unknown"):
                TrainingConfig.load(path)

    def test_dry_run_has_no_tensorflow_import_or_output_directories(self):
        """A `--dry-run` of the training entry point prints the config without importing
        TensorFlow or creating output directories.
        """
        with tempfile.TemporaryDirectory() as directory:
            config = TrainingConfig(
                checkpoint_dir=f"{directory}/checkpoints", log_dir=f"{directory}/logs"
            )
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config.to_dict()))
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from training.train import main; "
                    "main(['--config', sys.argv[1], '--dry-run']); "
                    "assert 'tensorflow' not in sys.modules",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(json.loads(result.stdout)["model"], "unet")
            self.assertFalse(Path(config.checkpoint_dir).exists())
            self.assertFalse(Path(config.log_dir).exists())


class PairingTests(unittest.TestCase):
    """Tests for pairing Cityscapes images with label files."""

    def test_pairs_by_exact_sample_name(self):
        """`discover_pairs` pairs an image with the label of the same sample name and
        raises FileNotFoundError when only a differently named label exists.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "leftImg8bit/train/city/city_000_001_leftImg8bit.png"
            label = root / "gtFine/train/city/city_000_001_gtFine_labelIds.png"
            for path in (image, label):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual(discover_pairs(root, "train"), [(str(image), str(label))])
            label.unlink()
            wrong_label = label.with_name("city_000_002_gtFine_labelIds.png")
            wrong_label.touch()
            with self.assertRaisesRegex(FileNotFoundError, "Missing label"):
                discover_pairs(root, "train")

    def test_empty_dataset_is_rejected(self):
        """`discover_pairs` raises FileNotFoundError when the split has no files."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                discover_pairs(directory, "val")


if __name__ == "__main__":
    unittest.main()
