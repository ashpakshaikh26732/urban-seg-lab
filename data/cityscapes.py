"""Pair files by sample name instead of relying on parallel sorted lists."""

from pathlib import Path


def discover_pairs(root, split):
    """Find matching Cityscapes image and label-ID files for a split.

    Args:
        root: Dataset root (str or Path) containing ``leftImg8bit`` and ``gtFine``.
        split: One of ``"train"``, ``"val"`` or ``"test"``.

    Returns:
        List of ``(image_path, label_path)`` string tuples, sorted by image path.
        Labels are the ``*_gtFine_labelIds.png`` files.

    Raises:
        ValueError: If ``split`` is not valid.
        FileNotFoundError: If no images are found, or an image has no label file.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid split: {split}")
    root = Path(root)
    image_dir = root / "leftImg8bit" / split
    label_dir = root / "gtFine" / split
    images = sorted(image_dir.glob("*/*_leftImg8bit.png"))
    if not images:
        raise FileNotFoundError(f"No Cityscapes images found in {image_dir}")
    pairs = []
    for image in images:
        label = (
            label_dir
            / image.parent.name
            / image.name.replace("_leftImg8bit.png", "_gtFine_labelIds.png")
        )
        if not label.is_file():
            raise FileNotFoundError(f"Missing label for {image}: {label}")
        pairs.append((str(image), str(label)))
    return pairs
