"""Predict an RGB mask from an image or a video; never train."""

import argparse
from pathlib import Path

from training.config import TrainingConfig


def predict_image(model, input_path, output_path, image_size):
    """Segment one image and save the colorized mask as a PNG.

    The mask is predicted at image_size, resized (nearest-neighbour) back to
    the original image size and colored with the Cityscapes palette.

    Args:
        model: Built Keras segmentation model.
        input_path: Path of the input image (3-channel decoded).
        output_path: Destination PNG path; parent directories are created.
        image_size: Model input size passed to preprocess_image.
    """
    import tensorflow as tf

    from data.pipeline import preprocess_image
    from utils.visualization import colorize

    from .runtime import final_prediction

    image = tf.io.decode_image(
        tf.io.read_file(str(input_path)), channels=3, expand_animations=False
    )
    original_size = tf.shape(image)[:2]
    inputs = preprocess_image(image, image_size)[tf.newaxis]
    outputs = final_prediction(model(inputs, training=False))
    mask = tf.argmax(outputs[0], axis=-1, output_type=tf.int32)
    mask = tf.image.resize(mask[..., tf.newaxis], original_size, method="nearest")
    colored = colorize(tf.squeeze(tf.cast(mask, tf.int32), -1))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tf.io.write_file(str(output_path), tf.io.encode_png(colored))


def predict_video(model, input_path, output_path, image_size):
    """Segment each frame of a video and write the colorized masks as MP4.

    The output keeps the input's frame size and frame rate.

    Args:
        model: Built Keras segmentation model.
        input_path: Path of the input video.
        output_path: Destination MP4 path; parent directories are created.
        image_size: Model input size passed to preprocess_image.

    Raises:
        OSError: If the input cannot be opened or the output cannot be written.
        ValueError: If the video has invalid dimensions or frame rate.
    """
    import cv2
    import tensorflow as tf

    from data.pipeline import preprocess_image
    from utils.visualization import colorize

    from .runtime import final_prediction

    capture = cv2.VideoCapture(str(input_path))
    writer = None
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video: {input_path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if width < 1 or height < 1 or fps <= 0:
            raise ValueError("Video has invalid dimensions or frame rate")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise OSError(f"Cannot write video: {output_path}")
        while True:
            available, frame = capture.read()
            if not available:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs = preprocess_image(rgb, image_size)[tf.newaxis]
            predictions = final_prediction(model(inputs, training=False))
            mask = tf.argmax(predictions[0], axis=-1, output_type=tf.int32)
            colored = colorize(mask).numpy()
            colored = cv2.resize(
                colored, (width, height), interpolation=cv2.INTER_NEAREST
            )
            writer.write(cv2.cvtColor(colored, cv2.COLOR_RGB2BGR))
    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main(argv=None):
    """CLI entry point: load a checkpoint and predict an image or video.

    Args:
        argv: Optional argument list; defaults to sys.argv[1:].
    """
    parser = argparse.ArgumentParser(
        description="Predict Cityscapes masks from saved weights"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory, prefix or .weights.h5",
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="RGB PNG, or MP4 with --video")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("input and output must be different files")
    if not Path(args.input).is_file():
        parser.error(f"input file does not exist: {args.input}")
    from .runtime import load_model

    config = TrainingConfig.load(args.config)
    model = load_model(config, args.checkpoint)
    predict = predict_video if args.video else predict_image
    predict(model, args.input, args.output, config.image_size)
    print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()
