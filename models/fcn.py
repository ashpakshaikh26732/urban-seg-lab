"""Architecture extracted from FCN.ipynb; checkpoint attribute names preserved."""

import tensorflow as tf


class Encoder(tf.keras.models.Model):
    def __init__(self, input_shape=(768, 1536, 3), weights=None):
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
        return self.encoder(inputs, training=training)


class Decoder(tf.keras.models.Model):
    def __init__(self, nclasses=19):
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
    def __init__(self, input_shape=(768, 1536, 3), n_classes=19, weights=None):
        super().__init__()
        self.Encoder = Encoder(input_shape, weights)
        self.Decoder = Decoder(n_classes)

    def call(self, inputs, training=False):
        x = self.Encoder(inputs, training=training)
        x = self.Decoder(x, training=training)
        return x
