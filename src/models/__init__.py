from .baseline_cnn import build_baseline_cnn
from .resnet import build_resnet50
from .densenet import build_densenet121
from .efficientnet import build_efficientnet_b3

MODEL_REGISTRY = {
    "BaselineCNN": {"build_fn": build_baseline_cnn, "model_type": 0},
    "ResNet50": {"build_fn": build_resnet50, "model_type": 1},
    "DenseNet121": {"build_fn": build_densenet121, "model_type": 2},
    "EfficientNetB3": {"build_fn": build_efficientnet_b3, "model_type": 3},
}

__all__ = [
    "build_baseline_cnn",
    "build_resnet50",
    "build_densenet121",
    "build_efficientnet_b3",
    "MODEL_REGISTRY",
]
