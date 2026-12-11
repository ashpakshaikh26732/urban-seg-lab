"""Map class IDs to the Cityscapes RGB palette."""

import tensorflow as tf

from data.labels import PALETTE


def colorize(mask):
    return tf.gather(tf.constant(PALETTE, dtype=tf.uint8), tf.cast(mask, tf.int32))
