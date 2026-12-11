"""Architecture extracted from Unet.ipynb; checkpoint attribute names preserved."""

import tensorflow as tf


class ConvBlock(tf.keras.layers.Layer):
    """Two stacked same-padded Conv2D layers sharing filters, kernel size and activation."""

    def __init__(
        self, n_filters, block_name, kernel_size=3, strides=(1, 1), activation="relu"
    ):
        """Create the two convolutions.

        Args:
            n_filters: Number of output filters of each convolution.
            block_name: Layer name; convs are named "<block_name>_conv1"/"_conv2".
            kernel_size: Convolution kernel size. Defaults to 3.
            strides: Convolution strides applied to both convs. Defaults to (1, 1).
            activation: Activation of both convs. Defaults to "relu".
        """
        super().__init__(name=block_name)
        self.conv1 = tf.keras.layers.Conv2D(
            n_filters,
            kernel_size,
            strides=strides,
            padding="same",
            activation=activation,
            name=f"{block_name}_conv1",
        )
        self.conv2 = tf.keras.layers.Conv2D(
            n_filters,
            kernel_size,
            strides=strides,
            padding="same",
            activation=activation,
            name=f"{block_name}_conv2",
        )

    def call(self, inputs, training=False):
        """Apply both convolutions in sequence.

        Args:
            inputs: Tensor (B, H, W, C).
            training: Unused; accepted for Keras API consistency.

        Returns:
            Tensor (B, H, W, n_filters) (for stride 1).
        """
        x = self.conv1(inputs)
        return self.conv2(x)


class Encoder(tf.keras.models.Model):
    """ResNet50 encoder returning the stride-32 bottleneck features and four skip features."""

    def __init__(self, input_shape=(640, 1280, 3), weights=None):
        """Build the ResNet50 backbone and the skip feature extractor.

        Args:
            input_shape: Input image shape (H, W, C). Defaults to (640, 1280, 3).
            weights: ResNet50 weights ("imagenet", a path, or None).
        """
        super().__init__(name="encoder")
        base = tf.keras.applications.ResNet50(
            include_top=False, weights=weights, input_shape=input_shape
        )
        layer_names = [
            "conv1_relu",  # 512 -> 256
            "conv2_block3_out",  # 256 -> 128
            "conv3_block4_out",  # 128 -> 64
            "conv4_block6_out",  # 64  -> 32
        ]
        outputs = [base.get_layer(name).output for name in layer_names]
        self.feature_extractor = tf.keras.Model(base.input, outputs)
        self.backbone = base  # for final bottleneck

    def call(self, inputs, training=False):
        """Extract skip features and the final backbone output.

        Args:
            inputs: Image batch of shape (B, H, W, C).
            training: Whether layers run in training mode. Defaults to False.

        Returns:
            Tuple (bottleneck, (f1, f2, f3, f4)). bottleneck is the final ResNet50
            output (stride 32, 2048 channels); f1..f4 are conv1_relu,
            conv2_block3_out, conv3_block4_out and conv4_block6_out features at
            strides 2, 4, 8 and 16 (64, 256, 512, 1024 channels).
        """
        f1, f2, f3, f4 = self.feature_extractor(inputs, training=training)
        bottleneck = self.backbone(inputs, training=training)  # 32 -> 16
        return bottleneck, (f1, f2, f3, f4)


class BottleNeck(tf.keras.layers.Layer):
    """Bottleneck: 1x1 conv reducing channels to 1024 followed by a 1024-filter ConvBlock."""

    def __init__(self):
        """Create the 1x1 reduction conv and the ConvBlock."""
        super().__init__(name="bottle_neck")
        self.reduce = tf.keras.layers.Conv2D(
            1024, (1, 1), padding="same", name="bottleneck_reduce"
        )
        self.block = ConvBlock(1024, "bottleneck")

    def call(self, x):
        """Transform encoder output into bottleneck features.

        Args:
            x: Encoder output tensor (B, h, w, C).

        Returns:
            Tensor (B, h, w, 1024).
        """
        x = self.reduce(x)
        return self.block(x)


class DecoderBlock(tf.keras.layers.Layer):
    """Decoder stage: 2x transpose-conv upsample, optional skip concat, dropout, ConvBlock."""

    def __init__(self, n_filters, dropout_rate, block_name):
        """Create the upsampling, concat, dropout and conv layers.

        Args:
            n_filters: Filters of the transpose conv and the ConvBlock.
            dropout_rate: Dropout rate applied after concatenation.
            block_name: Name prefix for the block and its layers.
        """
        super().__init__(name=block_name)
        self.up = tf.keras.layers.Conv2DTranspose(
            n_filters, (3, 3), strides=(2, 2), padding="same", name=f"{block_name}_up"
        )
        self.concat = tf.keras.layers.Concatenate(name=f"{block_name}_concat")
        self.dropout = tf.keras.layers.Dropout(
            dropout_rate, name=f"{block_name}_dropout"
        )
        self.conv_block = ConvBlock(n_filters, block_name)

    def call(self, x, skip=None, training=False):
        """Upsample, merge the skip connection and convolve.

        Args:
            x: Input tensor (B, h, w, C).
            skip: Optional skip tensor (B, 2h, 2w, Cs) concatenated on channels.
                If None, no concatenation is done.
            training: Whether dropout is active. Defaults to False.

        Returns:
            Tensor (B, 2h, 2w, n_filters).
        """
        x = self.up(x)
        if skip is not None:
            x = self.concat([x, skip])
        x = self.dropout(x, training=training)
        return self.conv_block(x)


class Decoder(tf.keras.models.Model):
    """U-Net decoder: five DecoderBlocks (four with skips) and a 1x1 classification conv."""

    def __init__(self, n_classes=19):
        """Create the decoder blocks and the final 1x1 conv.

        Args:
            n_classes: Number of output classes (logit channels). Defaults to 19.
        """
        super().__init__(name="decoder")
        self.dec1 = DecoderBlock(1024, 0.3, "dec1")
        self.dec2 = DecoderBlock(512, 0.3, "dec2")
        self.dec3 = DecoderBlock(256, 0.3, "dec3")
        self.dec4 = DecoderBlock(64, 0.3, "dec4")
        self.dec5 = DecoderBlock(32, 0.3, "dec5")
        self.final_conv = tf.keras.layers.Conv2D(
            n_classes, (1, 1), padding="same", name="final_conv"
        )

    def call(self, x, skips, training=False):
        """Decode bottleneck features back to input resolution.

        Args:
            x: Bottleneck tensor (B, H/32, W/32, 1024).
            skips: Tuple (f1, f2, f3, f4) of encoder features, strides 2 to 16.
            training: Whether dropout is active. Defaults to False.

        Returns:
            Logits tensor (B, H, W, n_classes). The last block (dec5) has no skip.
        """
        f1, f2, f3, f4 = skips
        x = self.dec1(x, f4, training=training)
        x = self.dec2(x, f3, training=training)
        x = self.dec3(x, f2, training=training)
        x = self.dec4(x, f1, training=training)
        x = self.dec5(x, training=training)
        return self.final_conv(x)


class Unet(tf.keras.models.Model):
    """U-Net segmentation model with a ResNet50 encoder and softmax output."""

    def __init__(self, input_shape=(640, 1280, 3), n_classes=19, weights=None):
        """Create the encoder, bottleneck, decoder and softmax.

        Args:
            input_shape: Input image shape (H, W, C). Defaults to (640, 1280, 3).
            n_classes: Number of segmentation classes. Defaults to 19.
            weights: ResNet50 weights ("imagenet", a path, or None).
        """
        super().__init__(name="unet_resnet50")
        self.encoder = Encoder(input_shape, weights)
        self.bottleneck = BottleNeck()
        self.decoder = Decoder(n_classes)
        self.softmax = tf.keras.layers.Softmax(axis=-1, name="softmax")

    def call(self, inputs, training=False):
        """Run the full model.

        Args:
            inputs: Image batch of shape (B, H, W, C).
            training: Whether dropout/BatchNormalization run in training mode.
                Defaults to False.

        Returns:
            Tensor (B, H, W, n_classes) of softmax probabilities.
        """
        bottleneck_feat, skips = self.encoder(inputs, training=training)
        x = self.bottleneck(bottleneck_feat)
        x = self.decoder(x, skips, training=training)
        return self.softmax(x)
