"""Initialize devices only when explicitly requested by an entry point."""

import tensorflow as tf


def create_strategy(device="auto"):
    if device == "tpu":
        resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
        tf.config.experimental_connect_to_cluster(resolver)
        tf.tpu.experimental.initialize_tpu_system(resolver)
        return tf.distribute.TPUStrategy(resolver)
    if device == "cpu":
        return tf.distribute.OneDeviceStrategy("/cpu:0")
    gpus = tf.config.list_physical_devices("GPU")
    if device == "gpu" and not gpus:
        raise RuntimeError("GPU requested, but TensorFlow found no GPUs")
    if gpus:
        return tf.distribute.MirroredStrategy()
    return tf.distribute.get_strategy()
