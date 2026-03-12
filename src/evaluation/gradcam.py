"""Gradient-weighted Class Activation Mapping (Grad-CAM)."""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import IMG_SIZE, IDX2LABEL


def _preprocess_for_model(img: tf.Tensor, model_type: int) -> tf.Tensor:
    from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_pp
    from tensorflow.keras.applications.densenet import preprocess_input as densenet_pp
    from tensorflow.keras.applications.efficientnet import preprocess_input as enet_pp

    img = tf.cast(img, tf.float32)
    if model_type == 0:
        return img / 255.0
    elif model_type == 1:
        return resnet_pp(img)
    elif model_type == 2:
        return densenet_pp(img)
    return enet_pp(img)


def _build_grad_model(model: keras.Model) -> keras.Model:
    """Create a model that outputs last conv features + predictions."""
    last_conv_tensor = model.get_layer("avg_pool").input
    return keras.models.Model(
        inputs=model.input,
        outputs=[last_conv_tensor, model.output],
    )


def make_gradcam_heatmap(
    model: keras.Model,
    img_array: tf.Tensor,
) -> tuple[np.ndarray, int]:
    """
    Compute Grad-CAM heatmap for a single preprocessed image batch.

    Returns:
        (heatmap, predicted_class_index)
    """
    grad_model = _build_grad_model(model)

    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Gradient is None – check model graph.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index.numpy())


def gradcam_overlay(
    model: keras.Model,
    image_path: str,
    model_type: int,
    alpha: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """
    Full Grad-CAM pipeline for a single image file.

    Returns:
        (original_uint8, overlay_rgb, predicted_label, heatmap_raw)
    """
    img = tf.io.read_file(image_path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)

    img_pre = _preprocess_for_model(img, model_type)
    orig_uint8 = tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8).numpy()

    img_input = tf.expand_dims(img_pre, 0)
    heatmap, pred_idx = make_gradcam_heatmap(model, img_input)
    pred_label = IDX2LABEL[pred_idx]

    heatmap_resized = cv2.resize(heatmap, (orig_uint8.shape[1], orig_uint8.shape[0]))
    heatmap_color = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    overlay = cv2.addWeighted(orig_uint8, 1 - alpha, heatmap_color, alpha, 0)
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    return orig_uint8, overlay, pred_label, heatmap
