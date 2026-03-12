"""EfficientNetB3 with ImageNet pretrained backbone."""

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB3

from config import IMG_SIZE, NUM_CLASSES


def build_efficientnet_b3(
    input_shape=IMG_SIZE + (3,),
    num_classes=NUM_CLASSES,
):
    base_model = EfficientNetB3(
        include_top=False, weights="imagenet", input_shape=input_shape
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="pred")(x)

    return keras.Model(inputs, outputs, name="efficientnetb3_covid")
