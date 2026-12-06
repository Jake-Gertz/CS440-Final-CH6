"""
cnn.py - the small CNN that ships with the book's code (Model A).

This is the image model that the published repo actually trains. It is NOT the
ResNet-50 described in Section 6.4.1.1 of the book (that one lives in resnet.py).

Input:  a batch of grayscale "malware images", shape (batch, 32, 32, 1),
        with pixel values already scaled to the range 0.0 to 1.0.
Output: 2 raw scores (logits) per image, one for "benign" and one for "malware".
        The larger score is the prediction.

Architecture (unchanged from the original repo):
    Conv(16 filters, 3x3) -> MaxPool -> Conv(32 filters, 3x3) -> MaxPool
    -> Flatten -> Dense(128) -> Dropout -> Dense(2)
"""
import config
import tensorflow as tf
from tensorflow.keras import layers


class CNN_MAL(tf.keras.Model):
    def __init__(self, num_classes):
        """Initializes the CNN model
        :param num_classes: The number of classes in the dataset.
        """
        super(CNN_MAL, self).__init__(name="CNN_MAL")
        self.num_classes = num_classes

        def __graph__():
            # (No rescaling layer is needed: the images are already divided
            # by 255 when they are loaded in detection.py.)

            # First convolutional layer: 16 filters that each look at a 3x3
            # patch of pixels and learn a small visual pattern (edges, stripes).
            self.first_conv_layer = layers.Conv2D(16, 3, padding='same', activation='relu')
            # Max pooling halves the width and height (32x32 -> 16x16),
            # keeping only the strongest response in each 2x2 area.
            self.first_pooling_layer = layers.MaxPooling2D()
            # Second convolutional layer: 32 filters that combine the
            # first layer's patterns into larger ones (16x16 -> 8x8 after pooling).
            self.second_conv_layer = layers.Conv2D(32, 3, padding='same', activation='relu')
            self.second_pooling_layer = layers.MaxPooling2D()
            # Fully-connected (Dense) layer: flatten the 8x8x32 feature maps
            # into one long vector and learn combinations of them.
            self.flatten_layer = layers.Flatten()
            self.dense_layer = layers.Dense(128, activation='relu')
            # Dropout randomly zeroes some values during training only,
            # which helps prevent overfitting (memorizing the training set).
            self.dropout_layer = tf.keras.layers.Dropout(config.dropout)
            # Readout layer: one output score per class (benign, malware).
            self.output_layer = layers.Dense(num_classes)

        __graph__()

    def call(self, x_input, training=False):
        # Make sure the input has the shape (batch, width, height, channels).
        input_image = tf.reshape(x_input, [-1, config.img_width, config.img_height, config.channel])

        first_conv = self.first_conv_layer(input_image)
        first_conv_pool = self.first_pooling_layer(first_conv)

        second_conv = self.second_conv_layer(first_conv_pool)
        second_conv_pool = self.second_pooling_layer(second_conv)

        second_conv_pool_flatten = self.flatten_layer(second_conv_pool)
        dense_layer = self.dense_layer(second_conv_pool_flatten)
        # "training" tells dropout whether to be active (True) or off (False).
        dropout_layer = self.dropout_layer(dense_layer, training=training)

        logits = self.output_layer(dropout_layer)
        return logits
