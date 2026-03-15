#!/usr/bin/env python3
"""
Predict on a single X-ray image with Grad-CAM visualization.

Usage:
    python predict.py --image path/to/xray.png --model ResNet50
    python predict.py --image path/to/xray.png --weights checkpoints/ResNet50_best.keras
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import IDX2LABEL, RESULTS_DIR
from src.evaluation.gradcam import gradcam_overlay
from src.models import MODEL_REGISTRY


def _parse_args():
    parser = argparse.ArgumentParser(description="Single-image prediction with Grad-CAM")
    parser.add_argument("--image", required=True, help="Path to an X-ray image")
    parser.add_argument(
        "--model",
        default="ResNet50",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture (default: ResNet50)",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to weights file (default: checkpoints/<model>_best.keras)",
    )
    parser.add_argument("--save", action="store_true", help="Save output to results/")
    return parser.parse_args()


def main():
    args = _parse_args()

    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    entry = MODEL_REGISTRY[args.model]
    model_type = entry["model_type"]

    if args.weights:
        weights_path = args.weights
    else:
        base = os.path.join("checkpoints", f"{args.model}_best")
        weights_path = base + ".keras"
        if not os.path.isfile(weights_path):
            weights_path = base + ".h5"
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Weights not found: {weights_path}\n"
            f"Train the model first with: python train.py --models {args.model}"
        )

    print(f"Loading {args.model} from {weights_path} ...")
    model = keras.models.load_model(weights_path)

    original, overlay, pred_label, _ = gradcam_overlay(model, args.image, model_type)

    # Quick forward pass for confidence scores
    from src.evaluation.gradcam import _preprocess_for_model
    from config import IMG_SIZE

    img = tf.io.read_file(args.image)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img_pre = _preprocess_for_model(img, model_type)
    probs = model.predict(tf.expand_dims(img_pre, 0), verbose=0)[0]

    print(f"\nPrediction: {pred_label} ({probs[np.argmax(probs)]:.1%})")
    print("Class probabilities:")
    for idx, prob in enumerate(probs):
        bar = "#" * int(prob * 40)
        print(f"  {IDX2LABEL[idx]:20s} {prob:6.2%}  {bar}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original)
    axes[0].set_title("Original X-ray")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title(f"Grad-CAM → {pred_label} ({probs[np.argmax(probs)]:.1%})")
    axes[1].axis("off")

    plt.tight_layout()

    if args.save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        out_path = os.path.join(RESULTS_DIR, f"predict_{os.path.basename(args.image)}")
        fig.savefig(out_path, dpi=150)
        print(f"Saved to {out_path}")

    plt.show()


if __name__ == "__main__":
    main()
