"""JSON configuration that can be inspected without importing TensorFlow."""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from models import MODEL_NAMES


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable, validated training hyperparameters and paths.

    Attributes:
        model: Model name, one of ``MODEL_NAMES``.
        data_root: Cityscapes root directory.
        image_height: Input height; positive multiple of 32.
        image_width: Input width; positive multiple of 32.
        batch_size: Global batch size across all replicas.
        epochs: Maximum number of epochs.
        learning_rate: AdamW learning rate (> 0).
        weight_decay: AdamW weight decay (>= 0).
        checkpoint_dir: Directory for checkpoints.
        log_dir: Directory for TensorBoard logs and the saved config.
        backbone_weights: ``None`` or ``"imagenet"``.
        strategy: ``"auto"``, ``"cpu"``, ``"gpu"`` or ``"tpu"``.
        augment: Whether to augment training data.
        seed: Random seed.
        early_stopping_patience: Epochs without val_loss improvement before stopping.
        lr_patience: Epochs without val_loss improvement before halving the LR.
    """
    model: str = "unet"
    data_root: str = "datasets/cityscapes"
    image_height: int = 640
    image_width: int = 1280
    batch_size: int = 1  # Global batch size, across all replicas.
    epochs: int = 250
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    checkpoint_dir: str = "checkpoints/unet"
    log_dir: str = "runs/unet"
    backbone_weights: str | None = None
    strategy: str = "auto"
    augment: bool = True
    seed: int = 42
    early_stopping_patience: int = 15
    lr_patience: int = 5

    def __post_init__(self):
        """Validate field values.

        Raises:
            ValueError: If any field is out of range or not an allowed value.
        """
        if self.model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        for name in ("image_height", "image_width"):
            value = getattr(self, name)
            if type(value) is not int or value < 32 or value % 32:
                raise ValueError(f"{name} must be a positive multiple of 32")
        for name in ("batch_size", "epochs", "early_stopping_patience", "lr_patience"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError(
                "learning_rate must be positive and weight_decay nonnegative"
            )
        if self.backbone_weights not in (None, "imagenet"):
            raise ValueError("backbone_weights must be null or 'imagenet'")
        if self.strategy not in ("auto", "cpu", "gpu", "tpu"):
            raise ValueError("strategy must be auto, cpu, gpu or tpu")

    @property
    def image_size(self):
        """Return the input size as ``(image_height, image_width)``."""
        return self.image_height, self.image_width

    @property
    def input_shape(self):
        """Return the model input shape ``(image_height, image_width, 3)``."""
        return (*self.image_size, 3)

    @classmethod
    def load(cls, path):
        """Create a config from a JSON file.

        Args:
            path: Path to a JSON object whose keys are config field names;
                omitted fields use their defaults.

        Returns:
            A validated ``TrainingConfig``.

        Raises:
            ValueError: If the JSON has unknown fields or values are invalid.
        """
        values = json.loads(Path(path).read_text())
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        return cls(**values)

    def to_dict(self):
        """Return the config as a plain dict of field names to values."""
        return asdict(self)
