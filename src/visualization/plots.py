"""Training history plots and sample prediction grids."""

import os
import random

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from config import IMG_SIZE, IDX2LABEL


def plot_history(history_list, title_prefix: str = "", save_path: str | None = None):
    """Plot accuracy and loss curves across all training phases."""
    keys = ["accuracy", "val_accuracy", "loss", "val_loss"]
    hist = {k: [] for k in keys}
    for h in history_list:
        for k in keys:
            if k in h.history:
                hist[k].extend(h.history[k])

    epochs_range = range(1, len(hist["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_range, hist["accuracy"], label="Train Acc")
    axes[0].plot(epochs_range, hist["val_accuracy"], label="Val Acc")
    axes[0].set_title(f"{title_prefix} – Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, hist["loss"], label="Train Loss")
    axes[1].plot(epochs_range, hist["val_loss"], label="Val Loss")
    axes[1].set_title(f"{title_prefix} – Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    plt.show()


def show_sample_predictions(
    model,
    paths,
    labels,
    model_type: int,
    num_images: int = 16,
    title: str = "Sample Predictions",
    save_path: str | None = None,
):
    """Display a grid of images with true vs predicted labels."""
    from src.evaluation.gradcam import _preprocess_for_model

    idxs = random.sample(range(len(paths)), min(num_images, len(paths)))
    cols = 4
    rows = (len(idxs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i, idx in enumerate(idxs):
        path = paths[idx]
        true_label = IDX2LABEL[labels[idx]]

        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)

        img_in = _preprocess_for_model(img, model_type)
        pred = model.predict(tf.expand_dims(img_in, 0), verbose=0)
        pred_label = IDX2LABEL[int(np.argmax(pred))]

        img_uint8 = tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8).numpy()

        axes[i].imshow(img_uint8)
        axes[i].axis("off")
        color = "green" if true_label == pred_label else "red"
        axes[i].set_title(f"T: {true_label}\nP: {pred_label}", fontsize=9, color=color)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)

    plt.show()
