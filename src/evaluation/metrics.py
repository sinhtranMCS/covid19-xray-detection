"""Model evaluation: classification report, confusion matrix, ROC-AUC."""

import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASS_NAMES
from src.data.pipeline import make_dataset


def evaluate_on_dataset(
    model,
    paths,
    labels,
    model_type: int,
    name: str = "Dataset",
    save_dir: str | None = None,
):
    """Run model.evaluate and produce a classification report + confusion matrix."""
    if len(paths) == 0:
        print(f"[{name}] No images to evaluate.")
        return

    ds = make_dataset(paths, labels, model_type=model_type, is_train=False)
    results = model.evaluate(ds, verbose=1)
    print(f"{name} – metrics: {dict(zip(model.metrics_names, results))}")

    y_true, y_pred = [], []
    for batch_images, batch_labels in ds:
        preds = model.predict(batch_images, verbose=0)
        y_true.extend(np.argmax(batch_labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print(f"\n{name} – Classification Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    _plot_confusion_matrix(y_true, y_pred, name, save_dir)


def _plot_confusion_matrix(y_true, y_pred, title: str, save_dir: str | None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="black",
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"{title} – Confusion Matrix")
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        safe_name = title.replace(" ", "_").replace("–", "-")
        plt.savefig(os.path.join(save_dir, f"{safe_name}_cm.png"), dpi=150)

    plt.show()
