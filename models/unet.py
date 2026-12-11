"""Architecture extracted from Unet.ipynb; checkpoint attribute names preserved."""

import tensorflow as tf


class ConvBlock(tf.keras.layers.Layer):
    def __init__(
        self, n_filters, block_name, kernel_size=3, strides=(1, 1), activation="relu"
    ):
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
        x = self.conv1(inputs)
        return self.conv2(x)


class Encoder(tf.keras.models.Model):
    def __init__(self, input_shape=(640, 1280, 3), weights=None):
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
        f1, f2, f3, f4 = self.feature_extractor(inputs, training=training)
        bottleneck = self.backbone(inputs, training=training)  # 32 -> 16
        return bottleneck, (f1, f2, f3, f4)


class BottleNeck(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__(name="bottle_neck")
        self.reduce = tf.keras.layers.Conv2D(
            1024, (1, 1), padding="same", name="bottleneck_reduce"
        )
        self.block = ConvBlock(1024, "bottleneck")

    def call(self, x):
        x = self.reduce(x)
        return self.block(x)


class DecoderBlock(tf.keras.layers.Layer):
    def __init__(self, n_filters, dropout_rate, block_name):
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
        x = self.up(x)
        if skip is not None:
            x = self.concat([x, skip])
        x = self.dropout(x, training=training)
        return self.conv_block(x)


class Decoder(tf.keras.models.Model):
    def __init__(self, n_classes=19):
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
        f1, f2, f3, f4 = skips
        x = self.dec1(x, f4, training=training)
        x = self.dec2(x, f3, training=training)
        x = self.dec3(x, f2, training=training)
        x = self.dec4(x, f1, training=training)
        x = self.dec5(x, training=training)
        return self.final_conv(x)


class Unet(tf.keras.models.Model):
    def __init__(self, input_shape=(640, 1280, 3), n_classes=19, weights=None):
        super().__init__(name="unet_resnet50")
        self.encoder = Encoder(input_shape, weights)
        self.bottleneck = BottleNeck()
        self.decoder = Decoder(n_classes)
        self.softmax = tf.keras.layers.Softmax(axis=-1, name="softmax")

    def call(self, inputs, training=False):
        bottleneck_feat, skips = self.encoder(inputs, training=training)
        x = self.bottleneck(bottleneck_feat)
        x = self.decoder(x, skips, training=training)
        return self.softmax(x)
