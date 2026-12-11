"""Accumulate a confusion matrix, consistently excluding void pixels."""

import tensorflow as tf


class SegmentationMetrics(tf.keras.metrics.Metric):
    """Dataset-level segmentation metrics from an accumulated confusion matrix.

    Rows of the (n_classes, n_classes) matrix are true classes and columns are
    predicted classes. Pixels whose label is outside [0, n_classes) (void) are
    excluded from all metrics.
    """

    def __init__(self, n_classes=19, name="segmentation", **kwargs):
        """Create the confusion-matrix state.

        Args:
            n_classes: Number of valid classes.
            name: Name of the metric.
            **kwargs: Forwarded to tf.keras.metrics.Metric.
        """
        super().__init__(name=name, **kwargs)
        self.n_classes = n_classes
        self.confusion = self.add_weight(
            name="confusion", shape=(n_classes, n_classes), initializer="zeros"
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        """Add a batch to the confusion matrix.

        Labels are resized to the prediction grid with nearest-neighbour
        interpolation; predictions are the argmax over the class axis.

        Args:
            y_true: Integer labels, shape (B, H, W) or (B, H, W, 1).
            y_pred: Class scores, shape (B, h, w, C).
            sample_weight: Optional scalar, per-example (B,), or per-pixel
                weights broadcastable to (B, H, W) (or (B, H, W, 1)).
        """
        if y_true.shape.rank == 3:
            y_true = y_true[..., tf.newaxis]
        y_true = tf.image.resize(y_true, tf.shape(y_pred)[1:3], method="nearest")
        labels = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        predictions = tf.reshape(tf.argmax(y_pred, axis=-1, output_type=tf.int32), [-1])
        valid = (labels >= 0) & (labels < self.n_classes)
        weights = None
        if sample_weight is not None:
            weights = tf.cast(sample_weight, tf.float32)
            # Scalars, per-example weights and per-pixel weights are supported.
            if weights.shape.rank == 1:
                weights = weights[:, tf.newaxis, tf.newaxis]
            if weights.shape.rank == 4:
                weights = tf.squeeze(weights, -1)
            weights = tf.broadcast_to(weights, tf.shape(y_true)[:3])
            weights = tf.boolean_mask(tf.reshape(weights, [-1]), valid)
        matrix = tf.math.confusion_matrix(
            tf.boolean_mask(labels, valid),
            tf.boolean_mask(predictions, valid),
            num_classes=self.n_classes,
            weights=weights,
            dtype=tf.float32,
        )
        self.confusion.assign_add(matrix)

    def result(self):
        """Compute metrics from the accumulated confusion matrix.

        With intersection = diag, total = row sum + column sum and
        union = total - intersection: IoU = intersection / union and
        Dice = 2 * intersection / total (0 where the denominator is 0). Means
        are taken only over classes with union > 0.

        Returns:
            Dict with "mean_iou" and "dice" (scalars), "per_class_iou" and
            "per_class_dice" (shape (n_classes,)), and "pixel_accuracy"
            (trace / total pixel count).
        """
        intersection = tf.linalg.diag_part(self.confusion)
        total = tf.reduce_sum(self.confusion, 0) + tf.reduce_sum(self.confusion, 1)
        union = total - intersection
        iou = tf.math.divide_no_nan(intersection, union)
        dice = tf.math.divide_no_nan(2.0 * intersection, total)
        present = tf.cast(union > 0, tf.float32)
        return {
            "mean_iou": tf.math.divide_no_nan(
                tf.reduce_sum(iou), tf.reduce_sum(present)
            ),
            "per_class_iou": iou,
            "dice": tf.math.divide_no_nan(tf.reduce_sum(dice), tf.reduce_sum(present)),
            "per_class_dice": dice,
            "pixel_accuracy": tf.math.divide_no_nan(
                tf.reduce_sum(intersection), tf.reduce_sum(self.confusion)
            ),
        }

    def reset_state(self):
        """Zero the confusion matrix."""
        self.confusion.assign(tf.zeros_like(self.confusion))
