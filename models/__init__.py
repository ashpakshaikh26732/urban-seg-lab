"""Model factory. Importing this package does not build models or download weights."""

MODEL_NAMES = ("fcn", "unet", "unet_plus_plus")


def build_model(name, input_shape, n_classes=19, weights=None):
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
