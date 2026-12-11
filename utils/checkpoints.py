"""Restore TensorFlow object checkpoints or Keras weight files explicitly."""

from pathlib import Path

import tensorflow as tf


def resolve_checkpoint(path):
    """Resolve a user-supplied path to a checkpoint path or weights file.

    A directory resolves to its latest TensorFlow checkpoint; a trailing
    ".index" is stripped.

    Args:
        path: Directory, checkpoint prefix, ".index" file or weights file.

    Returns:
        The checkpoint prefix or file path as a string.

    Raises:
        FileNotFoundError: If no checkpoint is found at the path.
    """
    path = str(path)
    if Path(path).is_dir():
        checkpoint = tf.train.latest_checkpoint(path)
        if checkpoint is None:
            raise FileNotFoundError(f"No TensorFlow checkpoint in {path}")
        return checkpoint
    if path.endswith(".index"):
        path = path[:-6]
    if not Path(path).is_file() and not Path(path + ".index").is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    return path


def restore_model(model, path):
    """Restore model weights from a TF checkpoint or a .weights.h5 file.

    The model must already be built. Fails if model objects are not matched
    by the checkpoint; extra checkpoint content (optimizer/epoch state) is
    ignored. For notebook checkpoints that stored UNet++ convolutions via
    optimizer variable references, those references are matched to the
    model's trainable variables.

    Args:
        model: Built Keras model.
        path: Checkpoint directory, prefix, ".index" file or .weights.h5 file.

    Returns:
        The resolved checkpoint path that was restored.

    Raises:
        ValueError: If a full ".keras" model file is given.
        FileNotFoundError: If the checkpoint cannot be found.
    """
    path = resolve_checkpoint(path)
    if path.endswith((".h5", ".keras")):
        if path.endswith(".keras"):
            raise ValueError(
                "Use a TensorFlow checkpoint or a .weights.h5 file, not a full .keras model"
            )
        model.load_weights(path)
    else:
        checkpoint_items = dict(tf.train.list_variables(path))
        objects = {"model": model}
        if any(
            name.startswith("optimizer/_trainable_variables/")
            for name in checkpoint_items
        ):
            # In the notebooks, list-held UNet++ convolutions were saved through
            # the optimizer's variable references rather than the model graph.
            # Match those references without allocating optimizer slots or
            # performing updates. Variable ordering is retained by the models.
            objects["optimizer"] = tf.train.Checkpoint(
                _trainable_variables=list(model.trainable_variables)
            )
        status = tf.train.Checkpoint(**objects).restore(path).expect_partial()
        status.assert_existing_objects_matched()
        status.expect_partial()  # Old checkpoints can also contain optimizer/epoch state.
    return path
