"""
resnet.py - the ResNet-50 transfer learning model described in the book (Model B).

NEW FILE (not in the original repo). The book (Section 6.4.1.1, Code 6.4)
describes this model, but the published code only contains the small CNN in
cnn.py. The book's snippet also had bugs (it called resnet50(...) instead of
ResNet50(...) and used MobileNetV2's preprocessing function), so this is a
corrected version of what the book describes.

Idea (transfer learning):
    ResNet-50 has already been trained on ImageNet (about 1.2 million everyday
    photos). Its layers already know how to detect general visual features like
    edges, textures, and repeated patterns. We reuse those layers as a frozen
    "feature extractor" and only train a small new layer on top that decides
    benign vs. malware.

Input:  a batch of grayscale malware images, shape (batch, H, W, 1), values 0.0 to 1.0.
Output: 2 logits per image (benign, malware).

Architecture (matches the book's Code 6.4):
    ResNet-50 base (frozen, ImageNet weights) -> GlobalAveragePooling
    -> Dropout(0.2) -> Dense(2)
"""
import config
import tensorflow as tf
from tensorflow.keras import layers


class RESNET_MAL(tf.keras.Model):
    def __init__(self, num_classes):
        """Initializes the ResNet-50 transfer learning model
        :param num_classes: The number of classes in the dataset.
        """
        super(RESNET_MAL, self).__init__(name="RESNET_MAL")
        self.num_classes = num_classes
        size = config.resnet_img_size

        # Load ResNet-50 without its original 1000-class ImageNet output layer
        # (include_top=False). It expects 3-channel (RGB) images.
        self.base_model = tf.keras.applications.ResNet50(
            input_shape=(size, size, 3),
            include_top=False,
            weights='imagenet')
        # Freeze the base: its weights will not change during the first
        # round of training. Only the new layers below are trained.
        self.base_model.trainable = False

        # Average each of ResNet's 2048 feature maps down to a single number,
        # giving one 2048-length vector per image.
        self.global_average_layer = layers.GlobalAveragePooling2D()
        # Dropout of 0.2, as in the book, to reduce overfitting.
        self.dropout_layer = layers.Dropout(0.2)
        # Readout layer: one score per class.
        self.prediction_layer = layers.Dense(num_classes)

    def call(self, x_input, training=False):
        # Our images are grayscale (1 channel) but ResNet needs 3 channels,
        # so copy the gray channel into R, G, and B.
        x = tf.image.grayscale_to_rgb(x_input)
        # ResNet's own preprocessing expects pixel values from 0 to 255,
        # so undo the divide-by-255 that happened when the image was loaded.
        x = tf.keras.applications.resnet50.preprocess_input(x * 255.0)
        # training=False keeps ResNet's batch normalization layers in
        # inference mode, even while fine-tuning. This is the standard
        # recommendation for transfer learning in TensorFlow.
        x = self.base_model(x, training=False)
        x = self.global_average_layer(x)
        x = self.dropout_layer(x, training=training)
        logits = self.prediction_layer(x)
        return logits

    def unfreeze_top_layers(self, num_layers):
        """Fine-tuning step suggested by the book: after the new top layer is
        trained, unfreeze the last `num_layers` layers of ResNet-50 so they can
        adjust slightly to malware images (using a very low learning rate)."""
        self.base_model.trainable = True
        for layer in self.base_model.layers[:-num_layers]:
            layer.trainable = False
