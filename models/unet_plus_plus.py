"""Architecture extracted from UNET++.ipynb; checkpoint attribute names preserved."""

import tensorflow as tf


class Unet_plus_plus_convolutional_block(tf.keras.models.Model):
    """Two stacked 3x3 same-padded ReLU Conv2D layers, the basic UNet++ node block."""

    def __init__(self, n_filters, block_name, activation="relu", kernel_size=(3, 3)):
        """Create the two convolutions.

        Args:
            n_filters: Number of filters of each convolution.
            block_name: Name prefix; convs are named "<block_name>_conv1"/"_conv2".
            activation: Currently ignored; the convs always use "relu".
            kernel_size: Convolution kernel size. Defaults to (3, 3).
        """
        super().__init__()
        self.conv_layers = [
            tf.keras.layers.Conv2D(
                filters=n_filters,
                kernel_size=kernel_size,
                name=f"{block_name}_conv{i + 1}",
                padding="same",
                activation="relu",
            )
            for i in range(2)
        ]
        # Keras tracks list members for model.weights but TensorFlow object
        # checkpoints need direct attributes to save these layers reliably.
        self.conv1, self.conv2 = self.conv_layers

    def call(self, inputs):
        """Apply both convolutions in sequence.

        Args:
            inputs: Tensor (B, H, W, C).

        Returns:
            Tensor (B, H, W, n_filters).
        """
        x = inputs
        for layer in self.conv_layers:
            x = layer(x)
        return x


class Encoder_for_unt_plus_plus(tf.keras.models.Model):
    """ResNet50 encoder returning four skip features and their pooled, dropped-out versions."""

    def __init__(self, dropout_rate=0.3, input_shape=(384, 768, 3), weights=None):
        """Build the ResNet50 feature extractor, pooling and dropout layers.

        Args:
            dropout_rate: Dropout rate applied after each pooling. Defaults to 0.3.
            input_shape: Input image shape (H, W, C). Defaults to (384, 768, 3).
            weights: ResNet50 weights ("imagenet", a path, or None).
        """
        super().__init__()

        base = tf.keras.applications.resnet50.ResNet50(
            include_top=False, weights=weights, input_shape=input_shape
        )

        self.layer_names = [
            "conv1_relu",
            "conv2_block3_out",
            "conv3_block4_out",
            "conv4_block6_out",
        ]
        self.backbone = tf.keras.models.Model(
            inputs=base.input,
            outputs=[base.get_layer(n).output for n in self.layer_names],
        )

        self.pools = [
            tf.keras.layers.MaxPooling2D((2, 2), name=f"pool{i + 1}") for i in range(4)
        ]
        self.drops = [
            tf.keras.layers.Dropout(dropout_rate, name=f"drop{i + 1}") for i in range(4)
        ]

    def call(self, x, training=False):
        """Extract skip features and pool them.

        Args:
            x: Image batch of shape (B, H, W, C).
            training: Whether dropout is active. Defaults to False.

        Returns:
            Tuple (feats, pools): feats are four ResNet50 feature maps at strides
            2, 4, 8, 16; pools are the same maps after 2x2 max pooling and dropout
            (strides 4, 8, 16, 32).
        """

        feats = self.backbone(x, training=training)
        pools = []

        for i, f in enumerate(feats):
            p = self.pools[i](f)
            p = self.drops[i](p, training=training)
            pools.append(p)
        return feats, pools


class BottleNeck_for_unet_plus_plus(tf.keras.models.Model):
    """UNet++ bottleneck: a 1024-filter convolutional block."""

    def __init__(self):
        """Create the 1024-filter convolutional block."""
        super().__init__()
        self.bottle_neck = Unet_plus_plus_convolutional_block(
            n_filters=1024, block_name="bottle_neck"
        )

    def call(self, inputs, training=False):
        """Apply the bottleneck block.

        Args:
            inputs: Tensor (B, h, w, C), the deepest pooled encoder features.
            training: Unused; accepted for Keras API consistency.

        Returns:
            Tensor (B, h, w, 1024).
        """
        x = self.bottle_neck(inputs)
        return x


class Decoder_Block_for_unet_plus_plus(tf.keras.models.Model):
    """UNet++ node: upsample a deeper tensor, concat with same-level features, dropout, conv block."""

    def __init__(self, n_filters, dropout, block_name):
        """Create the conv block, dropout, transpose conv and concat layers.

        Args:
            n_filters: Filters of the conv block and the transpose conv.
            dropout: Dropout rate applied after concatenation.
            block_name: Name prefix for the conv block layers.
        """
        super().__init__()
        self.conv = Unet_plus_plus_convolutional_block(
            n_filters=n_filters, block_name=block_name
        )
        self.dropout = tf.keras.layers.Dropout(rate=dropout)
        self.convTranspose = tf.keras.layers.Conv2DTranspose(
            n_filters, kernel_size=(3, 3), strides=(2, 2), padding="same"
        )
        self.concat = tf.keras.layers.Concatenate()

    def call(self, conv_output_conc, inputs, training=False):
        """Fuse same-level features with an upsampled deeper tensor.

        The deeper tensor is upsampled 2x with a transpose conv (or resized if its
        spatial size is <= 1). If spatial sizes still differ, the smaller tensor is
        resized to the larger one before concatenation.

        Args:
            conv_output_conc: Same-level (already concatenated) features (B, H, W, C1).
            inputs: Deeper-level tensor (B, h, w, C2) to upsample.
            training: Whether dropout is active. Defaults to False.

        Returns:
            Tensor (B, H, W, n_filters) (spatial size may follow the larger operand
            when sizes mismatched).
        """

        if inputs.shape[1] <= 1 or inputs.shape[2] <= 1:
            target_size = (
                max(conv_output_conc.shape[1], 1),
                max(conv_output_conc.shape[2], 1),
            )
            u = tf.image.resize(inputs, target_size)
        else:
            u = self.convTranspose(inputs)

        if u.shape[1:3] != conv_output_conc.shape[1:3]:
            if (
                u.shape[1] * u.shape[2]
                < conv_output_conc.shape[1] * conv_output_conc.shape[2]
            ):
                u = tf.image.resize(
                    u, (conv_output_conc.shape[1], conv_output_conc.shape[2])
                )
            else:
                conv_output_conc = tf.image.resize(
                    conv_output_conc, (u.shape[1], u.shape[2])
                )

        c = self.concat([u, conv_output_conc])
        c = self.dropout(c, training=training)
        c = self.conv(c)
        return c


class Decoder_for_unet_plus_plus(tf.keras.models.Model):
    """UNet++ nested decoder with dense skip pathways and five deep-supervision heads."""

    def __init__(self, num_classes=19):
        """Create the nested decoder nodes, bottleneck, concats and output heads.

        Args:
            num_classes: Number of classes. Heads use softmax, or sigmoid when
                num_classes == 1. Defaults to 19.
        """
        super().__init__()

        self.decoder11 = Decoder_Block_for_unet_plus_plus(
            n_filters=64, dropout=0.3, block_name="skip_conv_block_11"
        )
        self.decoder12 = Decoder_Block_for_unet_plus_plus(
            n_filters=64, dropout=0.3, block_name="skip_conv_block_12"
        )
        self.decoder13 = Decoder_Block_for_unet_plus_plus(
            n_filters=64, dropout=0.3, block_name="skip_conv_block_13"
        )
        self.decoder14 = Decoder_Block_for_unet_plus_plus(
            n_filters=64, dropout=0.3, block_name="skip_conv_block_14"
        )
        self.decoder15 = Decoder_Block_for_unet_plus_plus(
            n_filters=256, dropout=0.3, block_name="skip_conv_block_15"
        )

        self.decoder21 = Decoder_Block_for_unet_plus_plus(
            n_filters=128, dropout=0.3, block_name="skip_conv_block_21"
        )
        self.decoder22 = Decoder_Block_for_unet_plus_plus(
            n_filters=128, dropout=0.3, block_name="skip_conv_block_22"
        )
        self.decoder23 = Decoder_Block_for_unet_plus_plus(
            n_filters=128, dropout=0.3, block_name="skip_conv_block_23"
        )

        self.decoder31 = Decoder_Block_for_unet_plus_plus(
            n_filters=256, dropout=0.3, block_name="skip_conv_block_31"
        )
        self.decoder32 = Decoder_Block_for_unet_plus_plus(
            n_filters=256, dropout=0.3, block_name="skip_conv_block_32"
        )

        self.decoder41 = Decoder_Block_for_unet_plus_plus(
            n_filters=512, dropout=0.3, block_name="skip_conv_block_41"
        )

        self.bottle_neck = BottleNeck_for_unet_plus_plus()

        self.concat12 = tf.keras.layers.Concatenate()
        self.concat13 = tf.keras.layers.Concatenate()
        self.concat14 = tf.keras.layers.Concatenate()

        self.concat22 = tf.keras.layers.Concatenate()
        self.concat23 = tf.keras.layers.Concatenate()
        self.concat32 = tf.keras.layers.Concatenate()

        self.output_layer11 = tf.keras.layers.Conv2D(
            num_classes,
            (1, 1),
            activation="sigmoid" if num_classes == 1 else "softmax",
            padding="same",
            name="output_layer11",
        )
        self.output_layer12 = tf.keras.layers.Conv2D(
            num_classes,
            (1, 1),
            activation="sigmoid" if num_classes == 1 else "softmax",
            padding="same",
            name="output_layer12",
        )
        self.output_layer13 = tf.keras.layers.Conv2D(
            num_classes,
            (1, 1),
            activation="sigmoid" if num_classes == 1 else "softmax",
            padding="same",
            name="output_layer13",
        )
        self.output_layer14 = tf.keras.layers.Conv2D(
            num_classes,
            (1, 1),
            activation="sigmoid" if num_classes == 1 else "softmax",
            padding="same",
            name="output_layer14",
        )
        self.output_layer15 = tf.keras.layers.Conv2D(
            num_classes,
            (1, 1),
            activation="sigmoid" if num_classes == 1 else "softmax",
            padding="same",
            name="output_layer15",
        )

    def call(self, convs_cont, pool_cont, training=False):
        """Run the nested decoder.

        Args:
            convs_cont: Tuple (f1, f2, f3, f4) of encoder features, strides 2 to 16.
            pool_cont: Tuple (p1, p2, p3, p4) of pooled encoder features, strides 4 to 32.
            training: Whether dropout is active. Defaults to False.

        Returns:
            Tuple of 5 per-class probability maps (output11 .. output15), each
            (B, h, w, num_classes). Outputs 11-14 are at stride 2; output15 is
            upsampled once more to full input resolution.
        """
        f1, f2, f3, f4 = convs_cont
        p1, p2, p3, p4 = pool_cont

        for i, feat in enumerate([f1, f2, f3, f4, p1, p2, p3, p4]):
            if feat.shape[1] < 1 or feat.shape[2] < 1:
                print(f"Warning: Feature map {i} has invalid dimensions: {feat.shape}")

        p5 = self.bottle_neck(p4)

        decoder41 = self.decoder41(f4, p5, training=training)

        decoder31 = self.decoder31(f3, p4, training=training)
        conc32 = self.concat32([f3, decoder31])
        decoder32 = self.decoder32(conc32, decoder41, training=training)

        decoder21 = self.decoder21(f2, p3, training=training)
        conc22 = self.concat22([f2, decoder21])
        decoder22 = self.decoder22(conc22, decoder31, training=training)
        conc23 = self.concat23([f2, decoder21, decoder22])
        decoder23 = self.decoder23(conc23, decoder32, training=training)

        decoder11 = self.decoder11(f1, p2, training=training)
        conc12 = self.concat12([f1, decoder11])
        decoder12 = self.decoder12(conc12, decoder21, training=training)
        conc13 = self.concat13([f1, decoder11, decoder12])
        decoder13 = self.decoder13(conc13, decoder22, training=training)
        conc14 = self.concat14([f1, decoder11, decoder12, decoder13])
        decoder14 = self.decoder14(conc14, decoder23, training=training)

        decoder15 = self.decoder15(decoder14, decoder14, training=training)

        output11 = self.output_layer11(decoder11)
        output12 = self.output_layer12(decoder12)
        output13 = self.output_layer13(decoder13)
        output14 = self.output_layer14(decoder14)
        output15 = self.output_layer15(decoder15)

        return output11, output12, output13, output14, output15


class Unet_plus_plus(tf.keras.models.Model):
    """UNet++ segmentation model with a ResNet50 encoder and deep supervision outputs."""

    def __init__(
        self, min_input_size=32, input_shape=(384, 768, 3), n_classes=19, weights=None
    ):
        """Create the encoder and nested decoder.

        Args:
            min_input_size: Minimum allowed input height and width. Defaults to 32.
            input_shape: Input image shape (H, W, C). Defaults to (384, 768, 3).
            n_classes: Number of segmentation classes. Defaults to 19.
            weights: ResNet50 weights ("imagenet", a path, or None).
        """
        super().__init__()
        self.min_input_size = min_input_size
        self.encoder = Encoder_for_unt_plus_plus(
            input_shape=input_shape, weights=weights
        )
        self.decoder = Decoder_for_unet_plus_plus(num_classes=n_classes)

    def call(self, inputs, training=False):
        """Run the full model.

        Args:
            inputs: Image batch of shape (B, H, W, C).
            training: Whether dropout is active. Defaults to False.

        Returns:
            Tuple of 5 probability maps (output11 .. output15), one per
            deep-supervision head.

        Raises:
            ValueError: If H or W is smaller than min_input_size.
        """

        input_shape = inputs.shape
        if input_shape[1] < self.min_input_size or input_shape[2] < self.min_input_size:
            raise ValueError(
                f"Input image dimensions must be at least {self.min_input_size}x{self.min_input_size}"
            )

        y, z = self.encoder(inputs, training=training)
        output11, output12, output13, output14, output15 = self.decoder(
            y, z, training=training
        )
        return output11, output12, output13, output14, output15
