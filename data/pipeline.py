"""Shared RGB/ResNet50 preprocessing for training, evaluation and prediction."""

import tensorflow as tf

from .cityscapes import discover_pairs
from .labels import IGNORE_LABEL, ORIGINAL_IDS


def preprocess_image(image, image_size):
    image = tf.image.resize(tf.cast(image, tf.float32), image_size)
    return tf.keras.applications.resnet50.preprocess_input(image)


def map_labels(labels):
    lookup = [IGNORE_LABEL] * 256
    for train_id, original_id in enumerate(ORIGINAL_IDS):
        lookup[original_id] = train_id
    return tf.gather(tf.constant(lookup, tf.int32), tf.cast(labels, tf.int32))


def load_pair(image_path, label_path, image_size, augment=False):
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
