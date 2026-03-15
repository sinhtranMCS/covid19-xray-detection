"""Two-phase training loop: frozen backbone -> fine-tuned backbone."""

import os

from tensorflow import keras

from config import (
    CHECKPOINT_DIR,
    EARLY_STOP_PATIENCE,
    FINETUNE_RATIO,
    LEARNING_RATE_PHASE1,
    LEARNING_RATE_PHASE2,
    MIN_LR,
    REDUCE_LR_FACTOR,
    REDUCE_LR_PATIENCE,
)
from src.data.pipeline import make_dataset
from src.evaluation.metrics import evaluate_on_dataset
from src.visualization.plots import plot_history

_BACKBONE_LOOKUP = {
    "ResNet50": "resnet50",
    "DenseNet121": "densenet121",
    "EfficientNetB3": "efficientnetb3",
}

_LOSS = keras.losses.CategoricalCrossentropy()
_METRICS = [
    "accuracy",
    keras.metrics.Precision(name="precision"),
    keras.metrics.Recall(name="recall"),
    keras.metrics.AUC(name="auc"),
]


def _get_callbacks(ckpt_path: str):
    return [
        keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LR,
            verbose=1,
        ),
    ]


def train_and_finetune(
    model_name: str,
    model_type: int,
    build_fn,
    train_paths,
    train_labels,
    val_paths,
    val_labels,
    class_weights: dict,
    epochs_phase1: int = 10,
    epochs_phase2: int = 10,
    test_sets: list | None = None,
    save_plots: bool = True,
    results_dir: str = "results",
):
    """
    Train a model in two phases and evaluate on test sets.

    Parameters
    ----------
    test_sets : list of dict, optional
        Each dict has keys ``paths``, ``labels``, ``name``.
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {model_name}: BUILD MODEL")
    print(f"{'='*60}")
    model = build_fn()
    model.summary()

    train_ds = make_dataset(train_paths, train_labels, model_type=model_type, is_train=True)
    val_ds = make_dataset(val_paths, val_labels, model_type=model_type, is_train=False)

    ckpt_path = os.path.join(CHECKPOINT_DIR, f"{model_name}_best.keras")
    callbacks = _get_callbacks(ckpt_path)
    history_list = []

    # ── Phase 1: frozen backbone ──
    print(f"\n===== {model_name} – Phase 1 (Frozen) =====")
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE_PHASE1),
        loss=_LOSS,
        metrics=_METRICS,
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase1,
        callbacks=callbacks,
        class_weight=class_weights,
    )
    history_list.append(h1)

    # ── Phase 2: fine-tune top layers of backbone ──
    backbone_name = _BACKBONE_LOOKUP.get(model_name)
    if backbone_name and epochs_phase2 > 0:
        print(f"\n===== {model_name} – Phase 2 (Fine-tune) =====")
        backbone = model.get_layer(backbone_name)
        backbone.trainable = True

        ft_at = int(len(backbone.layers) * FINETUNE_RATIO)
        for i, layer in enumerate(backbone.layers):
            layer.trainable = i >= ft_at

        model.compile(
            optimizer=keras.optimizers.Adam(LEARNING_RATE_PHASE2),
            loss=_LOSS,
            metrics=_METRICS,
        )
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_phase2,
            callbacks=callbacks,
            class_weight=class_weights,
        )
        history_list.append(h2)

    # ── Load best checkpoint ──
    best_model = keras.models.load_model(ckpt_path)
    best_model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE_PHASE2),
        loss=_LOSS,
        metrics=_METRICS,
    )

    # ── Visualize & evaluate ──
    plot_history(
        history_list,
        title_prefix=model_name,
        save_path=os.path.join(results_dir, f"{model_name}_history.png") if save_plots else None,
    )

    if test_sets:
        for ts in test_sets:
            evaluate_on_dataset(
                best_model,
                ts["paths"],
                ts["labels"],
                model_type=model_type,
                name=f"{model_name} – {ts['name']}",
                save_dir=results_dir if save_plots else None,
            )

    return best_model
