"""Architecture extracted from FCN.ipynb; checkpoint attribute names preserved."""

import tensorflow as tf


class Encoder(tf.keras.models.Model):
    """ResNet50 backbone exposing five multi-scale feature maps (strides 2 to 32)."""

    def __init__(self, input_shape=(768, 1536, 3), weights=None):
        """Build the ResNet50 feature extractor.

        Args:
            input_shape: Input image shape (H, W, C). Defaults to (768, 1536, 3).
            weights: ResNet50 weights ("imagenet", a path, or None).
        """
        super().__init__()
        base_model = tf.keras.applications.ResNet50(
            include_top=False, weights=weights, input_shape=input_shape
        )

        self.layer_names = [
            "conv1_relu",
            "conv2_block3_out",
            "conv3_block4_out",
            "conv4_block6_out",
            "conv5_block3_out",
        ]

        self.outputs = [base_model.get_layer(name).output for name in self.layer_names]
        self.encoder = tf.keras.Model(inputs=base_model.input, outputs=self.outputs)

    def call(self, inputs, training=False):
        """Extract multi-scale features.

        Args:
            inputs: Image batch of shape (B, H, W, C).
            training: Whether layers run in training mode. Defaults to False.

        Returns:
            List of 5 feature maps [p1..p5] from conv1_relu, conv2_block3_out,
            conv3_block4_out, conv4_block6_out and conv5_block3_out, at strides
            2, 4, 8, 16 and 32 relative to the input.
        """
        return self.encoder(inputs, training=training)


class Decoder(tf.keras.models.Model):
    """FCN decoder: upsamples deep features and fuses shallower ones through 1x1 skip convs."""

    def __init__(self, nclasses=19):
        """Create the transpose-conv upsampling stages, skip projections and head.

        Args:
            nclasses: Number of output classes (channels of every stage). Defaults to 19.
        """
        super().__init__()

        self.upsample1 = tf.keras.layers.Conv2DTranspose(
            nclasses, kernel_size=(4, 4), strides=(2, 2), padding="same", use_bias=False
        )
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.relu1 = tf.keras.layers.ReLU()

        self.upsample2 = tf.keras.layers.Conv2DTranspose(
            nclasses, kernel_size=(4, 4), strides=(2, 2), padding="same", use_bias=False
        )
        self.bn2 = tf.keras.layers.BatchNormalization()
        self.relu2 = tf.keras.layers.ReLU()

        self.upsample3 = tf.keras.layers.Conv2DTranspose(
            nclasses, kernel_size=(4, 4), strides=(2, 2), padding="same", use_bias=False
        )
        self.bn3 = tf.keras.layers.BatchNormalization()
        self.relu3 = tf.keras.layers.ReLU()

        self.skip1 = tf.keras.layers.Conv2D(
            nclasses, kernel_size=(1, 1), padding="same", use_bias=False
        )
        self.skip1_bn = tf.keras.layers.BatchNormalization()
        self.skip1_relu = tf.keras.layers.ReLU()

        self.skip2 = tf.keras.layers.Conv2D(
            nclasses, kernel_size=(1, 1), padding="same", use_bias=False
        )
        self.skip2_bn = tf.keras.layers.BatchNormalization()
        self.skip2_relu = tf.keras.layers.ReLU()

        self.skip3 = tf.keras.layers.Conv2D(
            nclasses, kernel_size=(1, 1), padding="same", use_bias=False
        )
        self.skip3_bn = tf.keras.layers.BatchNormalization()
        self.skip3_relu = tf.keras.layers.ReLU()

        self.add1 = tf.keras.layers.Add()
        self.add2 = tf.keras.layers.Add()
        self.add3 = tf.keras.layers.Add()

        self.fcn4 = tf.keras.layers.Conv2DTranspose(
            nclasses, kernel_size=(4, 4), strides=(4, 4), padding="same", name="fcn4"
        )
        self.softmax = tf.keras.layers.Softmax(axis=-1)

    def call(self, inputs, training=False):
        """Decode encoder features into per-pixel class probabilities.

        Upsamples p5 by 2 and adds a projected p4 skip, repeats with p3 and p2, then
        upsamples by 4 to input resolution (p1 is unused).

        Args:
            inputs: Sequence of 5 encoder feature maps (p1, p2, p3, p4, p5).
            training: Whether BatchNormalization runs in training mode. Defaults to False.

        Returns:
            Tensor (B, H, W, nclasses) of softmax probabilities.
        """
        p1, p2, p3, p4, p5 = inputs

        o = self.upsample1(p5)
        o = self.bn1(o, training=training)
        o = self.relu1(o)
        skip = self.skip1(p4)
        skip = self.skip1_bn(skip, training=training)
        skip = self.skip1_relu(skip)
        o = self.add1([o, skip])

        o = self.upsample2(o)
        o = self.bn2(o, training=training)
        o = self.relu2(o)
        skip = self.skip2(p3)
        skip = self.skip2_bn(skip, training=training)
        skip = self.skip2_relu(skip)
        o = self.add2([o, skip])

        o = self.upsample3(o)
        o = self.bn3(o, training=training)
        o = self.relu3(o)
        skip = self.skip3(p2)
        skip = self.skip3_bn(skip, training=training)
        skip = self.skip3_relu(skip)
        o = self.add3([o, skip])

        fcn4 = self.fcn4(o)

        return self.softmax(fcn4)


class FCN(tf.keras.models.Model):
    """FCN segmentation model: ResNet50 Encoder followed by a skip-fusion Decoder."""

    def __init__(self, input_shape=(768, 1536, 3), n_classes=19, weights=None):
        """Create the encoder and decoder.

        Args:
            input_shape: Input image shape (H, W, C). Defaults to (768, 1536, 3).
            n_classes: Number of segmentation classes. Defaults to 19.
            weights: ResNet50 weights ("imagenet", a path, or None).
        """
        super().__init__()
        self.Encoder = Encoder(input_shape, weights)
        self.Decoder = Decoder(n_classes)

    def call(self, inputs, training=False):
        """Run the full model.

        Args:
            inputs: Image batch of shape (B, H, W, C).
            training: Whether layers run in training mode. Defaults to False.

        Returns:
            Tensor (B, H, W, n_classes) of softmax probabilities.
        """
        x = self.Encoder(inputs, training=training)
        x = self.Decoder(x, training=training)
        return x
