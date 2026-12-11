"""Build and restore a model without creating an optimizer or training state."""

import tensorflow as tf

from models import build_model
from utils.checkpoints import restore_model


def load_model(config, checkpoint):
    model = build_model(config.model, config.input_shape, weights=None)
    model(tf.zeros((1, *config.input_shape)), training=False)
    restore_model(model, checkpoint)
    return model


def final_prediction(outputs):
    return outputs[-1] if isinstance(outputs, (tuple, list)) else outputs
