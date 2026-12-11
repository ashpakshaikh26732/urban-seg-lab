"""Map class IDs to the Cityscapes RGB palette."""

import tensorflow as tf

from data.labels import PALETTE


def colorize(mask):
    """Map class IDs to Cityscapes palette colors.

    Args:
        mask: Integer class-ID tensor of any shape S (cast to int32).

    Returns:
        uint8 RGB tensor of shape S + (3,).
    """
    return tf.gather(tf.constant(PALETTE, dtype=tf.uint8), tf.cast(mask, tf.int32))
