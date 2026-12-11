"""Inference and checkpoint migration checks against archived notebook classes.

Each model runs in its own process to release TensorFlow memory between models.
Only class definitions are executed. No notebook training cells are executed.
"""

import argparse
import ast
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCES = {
    "fcn": ("FCN.ipynb", [33, 34, 35], "FCN"),
    "unet": ("Unet.ipynb", [33, 35, 36, 37, 38, 39], "Unet"),
    "unet_plus_plus": ("UNET++.ipynb", [31, 33, 34, 35, 36, 37], "Unet_plus_plus"),
}


def check_model(name):
    """Run the inference and checkpoint-migration check for one model.

    Builds the archived notebook classes for the model (class definitions only,
    shrunk to 64x64 inputs and without ImageNet weights), runs a forward pass,
    and saves a notebook-style checkpoint (model plus an unused SGD optimizer).
    The refactored model from `models.build_model` is then restored from that
    checkpoint and its outputs are compared with the original, and each output
    is checked to be a softmax over the last axis. No gradients are computed.

    Args:
        name: Key of `SOURCES` selecting the model ("fcn", "unet" or
            "unet_plus_plus").

    Raises:
        AssertionError: If the number of outputs, the restored outputs, the
            softmax sums or the final output shape do not match expectations.
    """
    import numpy as np
    import tensorflow as tf

    from models import build_model
    from utils.checkpoints import restore_model

    notebook, indices, class_name = SOURCES[name]
    cells = json.loads((Path("notebooks") / notebook).read_text())["cells"]
    classes = []
    for index in indices:
        source = "".join(cells[index]["source"])
        tree = ast.parse(source)
        classes.extend(
            ast.get_source_segment(source, node)
            for node in tree.body
            if isinstance(node, ast.ClassDef)
        )
    source = "\n\n".join(classes)
    # Use tiny inputs and disable downloads in the archived definitions only.
    source = source.replace("weights='imagenet'", "weights=None")
    source = source.replace("(768,1536,3)", "(64,64,3)")
    source = source.replace("(640,1280,3)", "(64,64,3)")
    source = source.replace("(384, 768, 3)", "(64,64,3)")
    namespace = {"tf": tf}
    exec(compile(source, notebook, "exec"), namespace)
    tf.keras.utils.set_random_seed(42)
    inputs = tf.random.uniform((1, 64, 64, 3))
    original = namespace[class_name]()
    predictions = original(inputs, training=False)
    expected = [value.numpy() for value in tf.nest.flatten(predictions)]
    with tempfile.TemporaryDirectory() as directory:
        # The notebooks saved model + optimizer. SGD gives the same trainable
        # variable reference paths without allocating Adam's large slot tensors.
        # build() creates state only; no gradients or updates are performed.
        optimizer = tf.keras.optimizers.SGD()
        optimizer.build(original.trainable_variables)
        checkpoint = tf.train.Checkpoint(model=original, optimizer=optimizer).save(
            str(Path(directory) / "ckpt")
        )
        del original, predictions, optimizer
        gc.collect()
        tf.keras.backend.clear_session()
        model = build_model(name, (64, 64, 3), weights=None)
        model(inputs, training=False)
        restore_model(model, checkpoint)
        actual = tf.nest.flatten(model(inputs, training=False))
        assert len(actual) == (5 if name == "unet_plus_plus" else 1)
        for reference, output in zip(expected, actual):
            np.testing.assert_allclose(output.numpy(), reference, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(tf.reduce_sum(output, axis=-1), 1, atol=1e-5)
        assert actual[-1].shape == (1, 64, 64, 19)
        print(
            f"{name}: inference and original-class checkpoint restoration passed",
            flush=True,
        )


def main():
    """Parse the command line and run the model checks.

    With `--model`, checks that single model in this process. Without it, runs
    each model in `SOURCES` in a separate subprocess so TensorFlow memory is
    released between models.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(SOURCES))
    args = parser.parse_args()
    if args.model:
        check_model(args.model)
    else:
        for name in SOURCES:
            subprocess.run(
                [sys.executable, "-m", "tests.check_models", "--model", name],
                check=True,
            )


if __name__ == "__main__":
    main()
