#!/usr/bin/env python3
"""
Train all 4 CNN architectures for COVID-19 X-ray classification.

Usage:
    python train.py                          # train all models
    python train.py --models ResNet50        # train only ResNet50
    python train.py --models ResNet50 DenseNet121
"""

import argparse
import os
import random
import sys

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from config import (
    BASE_CHEST_DIR,
    BASE_COVIDX_DIR,
    BASE_RADIO_DIR,
    EPOCHS_BASELINE,
    EPOCHS_PHASE1,
    EPOCHS_PHASE2,
    RESULTS_DIR,
    SEED,
    USE_CHESTX,
    USE_COVIDX,
)
from src.data import load_chestx_dataset, load_covidx_cxr2, load_radiography_dataset
from src.models import MODEL_REGISTRY
from src.training import train_and_finetune


def _seed_everything(seed: int):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)


def _parse_args():
    parser = argparse.ArgumentParser(description="Train COVID-19 X-ray models")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_REGISTRY.keys()),
        choices=list(MODEL_REGISTRY.keys()),
        help="Which model(s) to train (default: all)",
    )
    parser.add_argument("--radio-dir", default=BASE_RADIO_DIR)
    parser.add_argument("--covidx-dir", default=BASE_COVIDX_DIR)
    parser.add_argument("--chest-dir", default=BASE_CHEST_DIR)
    parser.add_argument("--results-dir", default=RESULTS_DIR)
    parser.add_argument("--no-covidx", action="store_true")
    parser.add_argument("--no-chestx", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()
    _seed_everything(SEED)

    print("TensorFlow:", tf.__version__)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))

    # ── 1. Load primary dataset ──
    radio_paths, radio_labels = load_radiography_dataset(args.radio_dir)
    if len(radio_paths) == 0:
        print("ERROR: No images found in Radiography dataset. Check --radio-dir.")
        sys.exit(1)

    # ── 2. Train / Val / Test split (70 / 15 / 15) ──
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        radio_paths, radio_labels, test_size=0.3, stratify=radio_labels, random_state=SEED
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths, temp_labels, test_size=0.5, stratify=temp_labels, random_state=SEED
    )

    print(f"\nSplit: train={len(train_paths)}, val={len(val_paths)}, test={len(test_paths)}")

    # ── 3. Class weights ──
    cw_array = compute_class_weight("balanced", classes=np.unique(train_labels), y=train_labels)
    class_weights = {i: w for i, w in enumerate(cw_array)}
    print("Class weights:", class_weights)

    # ── 4. External test sets ──
    test_sets = [{"paths": test_paths, "labels": test_labels, "name": "Radiography Test"}]

    use_covidx = USE_COVIDX and not args.no_covidx
    use_chestx = USE_CHESTX and not args.no_chestx

    if use_covidx:
        cx_paths, cx_labels = load_covidx_cxr2(args.covidx_dir)
        if len(cx_paths) > 0:
            test_sets.append({"paths": cx_paths, "labels": cx_labels, "name": "COVIDx CXR-2"})

    if use_chestx:
        ch_paths, ch_labels = load_chestx_dataset(args.chest_dir)
        if len(ch_paths) > 0:
            test_sets.append({"paths": ch_paths, "labels": ch_labels, "name": "ChestX-ray8"})

    # ── 5. Train selected models ──
    os.makedirs(args.results_dir, exist_ok=True)
    trained = {}

    for name in args.models:
        entry = MODEL_REGISTRY[name]
        is_baseline = name == "BaselineCNN"
        ep1 = EPOCHS_BASELINE if is_baseline else EPOCHS_PHASE1
        ep2 = 0 if is_baseline else EPOCHS_PHASE2

        model = train_and_finetune(
            model_name=name,
            model_type=entry["model_type"],
            build_fn=entry["build_fn"],
            train_paths=train_paths,
            train_labels=train_labels,
            val_paths=val_paths,
            val_labels=val_labels,
            class_weights=class_weights,
            epochs_phase1=ep1,
            epochs_phase2=ep2,
            test_sets=test_sets,
            save_plots=True,
            results_dir=args.results_dir,
        )
        trained[name] = model

    print(f"\nAll done. Checkpoints saved to '{args.results_dir}/' and 'checkpoints/'.")
    return trained


if __name__ == "__main__":
    main()
