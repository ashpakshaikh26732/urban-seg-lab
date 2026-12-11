"""Notebook loss formulas with safe handling of the Cityscapes void label."""

import tensorflow as tf

# Per-class cross-entropy weights, indexed by class id (19 Cityscapes classes).
CLASS_WEIGHTS = (
    0.1,
    0.2,
    0.5,
    0.7,
    0.8,
    1.0,
    1.2,
    1.3,
    0.6,
    0.9,
    0.4,
    1.5,
    1.6,
    1.1,
    1.7,
    1.8,
    1.9,
    2.0,
    2.1,
)


def prepare_targets(y_true, y_pred):
    """Resize labels to the prediction grid and build a valid-pixel mask.

    Labels are cast to int32, resized to the prediction's spatial size with
    nearest-neighbour interpolation, and any label outside [0, num_classes)
    (e.g. the Cityscapes void label) is marked invalid and replaced by 0.

    Args:
        y_true: Integer label map of shape (B, H, W) or (B, H, W, 1).
        y_pred: Class scores of shape (B, h, w, C); only its shape is used.

    Returns:
        Tuple (safe_labels, mask): int32 labels of shape (B, h, w) with
        invalid pixels set to 0, and a float32 mask of shape (B, h, w) that is
        1.0 on valid pixels and 0.0 elsewhere.
    """
    y_true = tf.cast(y_true, tf.int32)
    if y_true.shape.rank == 3:
        y_true = y_true[..., tf.newaxis]
    y_true = tf.image.resize(y_true, tf.shape(y_pred)[1:3], method="nearest")
    y_true = tf.cast(tf.squeeze(y_true, -1), tf.int32)
    valid = (y_true >= 0) & (y_true < tf.shape(y_pred)[-1])
    safe_labels = tf.where(valid, y_true, 0)
    return safe_labels, tf.cast(valid, tf.float32)


class DiceLoss(tf.keras.losses.Loss):
    """Soft multi-class Dice loss with void pixels masked out.

    Per sample and class: dice = (2*sum(t*p) + smooth) / (sum(t + p) + smooth),
    summed over valid pixels only, with t the one-hot target and p the
    predicted probability. The loss is 1 - mean(dice over classes). Classes
    absent from both target and prediction contribute dice ~= 1. Reduction is
    "none", so one loss value per sample is returned.
    """

    def __init__(self, smooth=1e-6, name="DiceLoss"):
        """Initialize the loss.

        Args:
            smooth: Smoothing constant added to numerator and denominator.
            name: Name of the loss.
        """
        super().__init__(reduction="none", name=name)
        self.smooth = smooth

    def compute_per_sample(self, y_true, y_pred):
        """Compute the Dice loss for each sample.

        Args:
            y_true: Integer labels, shape (B, H, W) or (B, H, W, 1).
            y_pred: Predicted class probabilities, shape (B, h, w, C).

        Returns:
            Float32 tensor of shape (B,) with values in roughly [0, 1].
        """
        y_pred = tf.cast(y_pred, tf.float32)
        labels, mask = prepare_targets(y_true, y_pred)
        target = tf.one_hot(labels, tf.shape(y_pred)[-1])
        mask = mask[..., tf.newaxis]
        intersection = tf.reduce_sum(target * y_pred * mask, axis=[1, 2])
        total = tf.reduce_sum((target + y_pred) * mask, axis=[1, 2])
        dice = (2.0 * intersection + self.smooth) / (total + self.smooth)
        return 1.0 - tf.reduce_mean(dice, axis=-1)

    def call(self, y_true, y_pred):
        """Keras entry point; returns per-sample Dice loss, shape (B,)."""
        return self.compute_per_sample(y_true, y_pred)


class SemanticSegmentationLoss(tf.keras.losses.Loss):
    """Weighted cross-entropy plus Dice loss, ignoring void pixels.

    loss = alpha * CE + beta * Dice, where CE is the sparse categorical
    cross-entropy (on probabilities) scaled per pixel by CLASS_WEIGHTS and
    averaged over valid pixels (sum(ce * weight * mask) / sum(mask)), and
    Dice is DiceLoss. Reduction is "none", so one value per sample is returned.
    """

    def __init__(self, alpha=1.0, beta=1.0, name="SemanticSegmentationLoss"):
        """Initialize the loss.

        Args:
            alpha: Multiplier of the weighted cross-entropy term.
            beta: Multiplier of the Dice term.
            name: Name of the loss.
        """
        super().__init__(reduction="none", name=name)
        self.alpha = alpha
        self.beta = beta
        self.dice_loss = DiceLoss()

    def compute_per_sample(self, y_true, y_pred):
        """Compute the combined loss for each sample.

        Args:
            y_true: Integer labels, shape (B, H, W) or (B, H, W, 1).
            y_pred: Predicted class probabilities, shape (B, h, w, C).

        Returns:
            Float32 tensor of shape (B,).
        """
        y_pred = tf.cast(y_pred, tf.float32)
        labels, mask = prepare_targets(y_true, y_pred)
        ce = tf.keras.losses.sparse_categorical_crossentropy(labels, y_pred)
        weights = tf.gather(tf.constant(CLASS_WEIGHTS, tf.float32), labels)
        ce = tf.math.divide_no_nan(
            tf.reduce_sum(ce * weights * mask, axis=[1, 2]),
            tf.reduce_sum(mask, axis=[1, 2]),
        )
        return self.alpha * ce + self.beta * self.dice_loss.compute_per_sample(
            y_true, y_pred
        )

    def call(self, y_true, y_pred):
        """Keras entry point; returns the per-sample loss, shape (B,)."""
        return self.compute_per_sample(y_true, y_pred)


class DeepSupervisionLoss:
    """Mean of unweighted masked cross-entropy over several output heads.

    Each head's loss is sum(ce * mask) / sum(mask) per sample (no class
    weights, no Dice term); the head losses are averaged.
    """

    def __init__(self, ignore_last=False):
        """Initialize the loss.

        Args:
            ignore_last: If True, drop the final prediction (the last head)
                from the average.
        """
        self.ignore_last = ignore_last

    def compute_per_sample(self, y_true, y_preds):
        """Average the masked cross-entropy over the supervised heads.

        Args:
            y_true: Integer labels, shape (B, H, W) or (B, H, W, 1).
            y_preds: Sequence of probability tensors, each (B, h_i, w_i, C).

        Returns:
            Float32 tensor of shape (B,).

        Raises:
            ValueError: If no predictions remain to supervise.
        """
        predictions = y_preds[:-1] if self.ignore_last else y_preds
        if not predictions:
            raise ValueError("Deep supervision requires at least one prediction")
        losses = []
        for prediction in predictions:
            prediction = tf.cast(prediction, tf.float32)
            labels, mask = prepare_targets(y_true, prediction)
            ce = tf.keras.losses.sparse_categorical_crossentropy(labels, prediction)
            losses.append(
                tf.math.divide_no_nan(
                    tf.reduce_sum(ce * mask, axis=[1, 2]),
                    tf.reduce_sum(mask, axis=[1, 2]),
                )
            )
        return tf.add_n(losses) / len(losses)

    def compute_batch_loss(self, y_true, y_preds):
        """Return the per-sample loss averaged over the batch (scalar)."""
        return tf.reduce_mean(self.compute_per_sample(y_true, y_preds))

    def __call__(self, y_true, y_preds):
        """Alias for compute_batch_loss; returns a scalar loss."""
        return self.compute_batch_loss(y_true, y_preds)
