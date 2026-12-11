"""Shared RGB/ResNet50 preprocessing for training, evaluation and prediction."""

import tensorflow as tf

from .cityscapes import discover_pairs
from .labels import IGNORE_LABEL, ORIGINAL_IDS


def preprocess_image(image, image_size):
    """Resize an RGB image and apply ResNet50 preprocessing.

    Args:
        image: Image tensor/array of shape (H, W, 3), any numeric dtype.
        image_size: Target ``(height, width)``.

    Returns:
        float32 tensor of shape ``(*image_size, 3)``, ResNet50-preprocessed
        (RGB to BGR, ImageNet mean subtracted).
    """
    image = tf.image.resize(tf.cast(image, tf.float32), image_size)
    return tf.keras.applications.resnet50.preprocess_input(image)


def map_labels(labels):
    """Map raw Cityscapes label IDs to contiguous training IDs.

    Args:
        labels: Integer-valued tensor of raw label IDs (0-255), any shape.

    Returns:
        int32 tensor of the same shape with values 0-18 for the training
        classes (index in ``ORIGINAL_IDS``) and ``IGNORE_LABEL`` otherwise.
    """
    lookup = [IGNORE_LABEL] * 256
    for train_id, original_id in enumerate(ORIGINAL_IDS):
        lookup[original_id] = train_id
    return tf.gather(tf.constant(lookup, tf.int32), tf.cast(labels, tf.int32))


def load_pair(image_path, label_path, image_size, augment=False):
    """Load, resize and optionally augment one image/label pair.

    Args:
        image_path: Path to an RGB PNG image.
        label_path: Path to a single-channel PNG of raw label IDs.
        image_size: Target ``(height, width)``.
        augment: If True, apply a random horizontal flip (to image and label)
            and random brightness (to the image only).

    Returns:
        Tuple ``(image, label)``: image is float32 ``(H, W, 3)`` after ResNet50
        preprocessing; label is int32 ``(H, W, 1)`` of training IDs.
    """
    image = tf.io.decode_png(tf.io.read_file(image_path), channels=3)
    label = tf.io.decode_png(tf.io.read_file(label_path), channels=1)
    image = tf.image.resize(tf.cast(image, tf.float32), image_size)
    label = tf.image.resize(label, image_size, method="nearest")
    label = map_labels(label)
    if augment:
        flip = tf.random.uniform(()) > 0.5
        image = tf.cond(flip, lambda: tf.image.flip_left_right(image), lambda: image)
        label = tf.cond(flip, lambda: tf.image.flip_left_right(label), lambda: label)
        image = tf.image.random_brightness(image / 255.0, max_delta=0.1)
        image = tf.clip_by_value(image, 0.0, 1.0) * 255.0
    return tf.keras.applications.resnet50.preprocess_input(image), label


def build_dataset(
    root, split, image_size, batch_size, augment=False, seed=42, drop_remainder=False
):
    """Build a batched ``tf.data`` pipeline for a Cityscapes split.

    Args:
        root: Dataset root directory.
        split: ``"train"``, ``"val"`` or ``"test"``. Only ``"train"`` is shuffled.
        image_size: Target ``(height, width)``.
        batch_size: Batch size of the returned dataset.
        augment: Whether to apply training augmentation in ``load_pair``.
        seed: Shuffle seed (train split only).
        drop_remainder: Drop the final incomplete batch.

    Returns:
        Prefetched ``tf.data.Dataset`` yielding ``(images, labels)`` with shapes
        ``(B, H, W, 3)`` and ``(B, H, W, 1)``. Auto-sharding is set to DATA.

    Raises:
        ValueError: If ``split`` is invalid.
        FileNotFoundError: If images or matching labels are missing.
    """
    images, labels = zip(*discover_pairs(root, split))
    dataset = tf.data.Dataset.from_tensor_slices((list(images), list(labels)))
    if split == "train":
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(
        lambda image, label: load_pair(image, label, image_size, augment),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = (
        tf.data.experimental.AutoShardPolicy.DATA
    )
    dataset = dataset.with_options(options)
    return dataset.batch(batch_size, drop_remainder=drop_remainder).prefetch(
        tf.data.AUTOTUNE
    )
