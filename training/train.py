"""Run with python -m training.train; importing this file never starts training."""

import argparse
import json

from .config import TrainingConfig


def main(argv=None):
    """Parse arguments, load the config and run training.

    Args:
        argv: Optional list of CLI arguments (defaults to ``sys.argv[1:]``).
            Supports ``--config`` (required), ``--resume``, ``--weights``
            and ``--dry-run``.

    Returns:
        None. With ``--dry-run`` the config is printed as JSON and nothing else
        runs; otherwise ``Trainer.train`` is called (TensorFlow imported lazily).

    Raises:
        SystemExit: On argument errors, including both ``--resume`` and ``--weights``.
    """
    parser = argparse.ArgumentParser(
        description="Train one Cityscapes segmentation model"
    )
    parser.add_argument("--config", required=True, help="Path to a JSON configuration")
    parser.add_argument(
        "--resume", help="TensorFlow checkpoint directory or prefix (model + optimizer)"
    )
    parser.add_argument(
        "--weights", help="Initialize model weights without resuming optimizer/epoch"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print config; no TensorFlow or data access",
    )
    args = parser.parse_args(argv)
    if args.resume and args.weights:
        parser.error("choose either --resume or --weights")
    config = TrainingConfig.load(args.config)
    if args.dry_run:
        print(json.dumps(config.to_dict(), indent=2))
        return
    from .trainer import Trainer

    Trainer(config, resume=args.resume, weights=args.weights).train()


if __name__ == "__main__":
    main()
