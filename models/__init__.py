"""Model factory. Importing this package does not build models or download weights."""

MODEL_NAMES = ("fcn", "unet", "unet_plus_plus")


def build_model(name, input_shape, n_classes=19, weights=None):
    """Build a segmentation model by name.

    Args:
        name: One of MODEL_NAMES ("fcn", "unet", "unet_plus_plus").
        input_shape: Input image shape (H, W, C) forwarded to the model.
        n_classes: Number of output segmentation classes. Defaults to 19.
        weights: ResNet50 backbone weights ("imagenet", a path, or None).

    Returns:
        The constructed (not yet built or compiled) tf.keras model.

    Raises:
        ValueError: If name is not in MODEL_NAMES.
    """
    if name == "fcn":
        from .fcn import FCN

        constructor = FCN
    elif name == "unet":
        from .unet import Unet

        constructor = Unet
    elif name == "unet_plus_plus":
        from .unet_plus_plus import Unet_plus_plus

        constructor = Unet_plus_plus
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    return constructor(input_shape=input_shape, n_classes=n_classes, weights=weights)
