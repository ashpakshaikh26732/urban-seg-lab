"""Notebook loss formulas with safe handling of the Cityscapes void label."""

import tensorflow as tf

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
    y_true = tf.cast(y_true, tf.int32)
    if y_true.shape.rank == 3:
        y_true = y_true[..., tf.newaxis]
    y_true = tf.image.resize(y_true, tf.shape(y_pred)[1:3], method="nearest")
    y_true = tf.cast(tf.squeeze(y_true, -1), tf.int32)
    valid = (y_true >= 0) & (y_true < tf.shape(y_pred)[-1])
    safe_labels = tf.where(valid, y_true, 0)
    return safe_labels, tf.cast(valid, tf.float32)


class DiceLoss(tf.keras.losses.Loss):
    def __init__(self, smooth=1e-6, name="DiceLoss"):
        super().__init__(reduction="none", name=name)
        self.smooth = smooth

    def compute_per_sample(self, y_true, y_pred):
        y_pred = tf.cast(y_pred, tf.float32)
        labels, mask = prepare_targets(y_true, y_pred)
        target = tf.one_hot(labels, tf.shape(y_pred)[-1])
        mask = mask[..., tf.newaxis]
        intersection = tf.reduce_sum(target * y_pred * mask, axis=[1, 2])
        total = tf.reduce_sum((target + y_pred) * mask, axis=[1, 2])
        dice = (2.0 * intersection + self.smooth) / (total + self.smooth)
        return 1.0 - tf.reduce_mean(dice, axis=-1)

    def call(self, y_true, y_pred):
        return self.compute_per_sample(y_true, y_pred)


class SemanticSegmentationLoss(tf.keras.losses.Loss):
    def __init__(self, alpha=1.0, beta=1.0, name="SemanticSegmentationLoss"):
        super().__init__(reduction="none", name=name)
        self.alpha = alpha
        self.beta = beta
        self.dice_loss = DiceLoss()

    def compute_per_sample(self, y_true, y_pred):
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
        return self.compute_per_sample(y_true, y_pred)


class DeepSupervisionLoss:
    def __init__(self, ignore_last=False):
        self.ignore_last = ignore_last

    def compute_per_sample(self, y_true, y_preds):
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
        return tf.reduce_mean(self.compute_per_sample(y_true, y_preds))

    def __call__(self, y_true, y_preds):
        return self.compute_batch_loss(y_true, y_preds)
