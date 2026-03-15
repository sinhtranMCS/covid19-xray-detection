# COVID-19 Detection from Chest X-ray Images using Deep Learning

A comparative study of four CNN architectures — **Baseline CNN**, **ResNet50**, **DenseNet121**, and **EfficientNetB3** — for automated COVID-19 detection from chest X-ray images, with **Grad-CAM** explainability.

## Highlights

- **4 architectures** compared under identical conditions (same data splits, augmentation, and hyperparameters)
- **3 datasets** for robust evaluation: COVID-19 Radiography Database + COVIDx CXR-2 + NIH ChestX-ray8
- **Transfer Learning** with 2-phase fine-tuning strategy
- **Grad-CAM** heatmaps for model interpretability
- Modular, production-ready codebase

## Results


| Model          | Accuracy   | Precision  | Recall     | F1-Score   | AUC        |
| -------------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| Baseline CNN   | 90.61%     | 91.00%     | 92.21%     | 91.50%     | 0.9846     |
| EfficientNetB3 | 90.77%     | 88.24%     | 92.55%     | 89.90%     | 0.9870     |
| DenseNet121    | 93.67%     | 94.30%     | 94.95%     | 94.60%     | 0.9919     |
| **ResNet50**   | **94.20%** | **94.30%** | **95.29%** | **94.76%** | **0.9921** |


> ResNet50 achieves the best performance across all metrics with a 2-phase fine-tuning strategy.

### Sample prediction (Grad-CAM)

Model attention is visualized with Grad-CAM heatmaps. Below: one X-ray classified as **Viral Pneumonia** — left: original image, right: Grad-CAM overlay (regions the model focused on).

<p align="center">
  <img src="docs/gradcam_sample.png" alt="Grad-CAM sample" width="800"/>
</p>

*Generated with `predict.py --image path/to/xray.png --model ResNet50 --save`.*

## Project Structure

```
├── config.py                   # Hyperparameters, paths, class names
├── train.py                    # CLI: train all or selected models
├── predict.py                  # CLI: single-image prediction + Grad-CAM
├── requirements.txt
│
├── src/
│   ├── data/
│   │   ├── radiography.py      # COVID-19 Radiography Database loader
│   │   ├── covidx.py           # COVIDx CXR-2 loader
│   │   ├── chestx.py           # NIH ChestX-ray8 loader
│   │   └── pipeline.py         # tf.data pipeline + augmentation
│   ├── models/
│   │   ├── baseline_cnn.py     # Custom 4-block CNN
│   │   ├── resnet.py           # ResNet50 (ImageNet pretrained)
│   │   ├── densenet.py         # DenseNet121 (ImageNet pretrained)
│   │   └── efficientnet.py     # EfficientNetB3 (ImageNet pretrained)
│   ├── training/
│   │   └── trainer.py          # 2-phase training loop
│   ├── evaluation/
│   │   ├── metrics.py          # Classification report + confusion matrix
│   │   └── gradcam.py          # Grad-CAM implementation
│   └── visualization/
│       └── plots.py            # Training curves + sample predictions
│
├── notebooks/                  # Jupyter notebooks for exploration
├── results/                    # Generated plots and metrics
└── checkpoints/                # Saved model weights (auto-created)
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare datasets

Download and place the datasets (or set environment variables):


| Dataset                                                                                                      | Default Path                                    | Env Variable |
| ------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- | ------------ |
| [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | `/kaggle/input/covid19-radiography-dataset/...` | `RADIO_DIR`  |
| [COVIDx CXR-2](https://www.kaggle.com/datasets/andyczhao/covidx-cxr2)                                        | `/kaggle/input/covidx-cxr2`                     | `COVIDX_DIR` |
| [NIH ChestX-ray8](https://www.kaggle.com/datasets/nih-chest-xrays/data)                                      | `/kaggle/input/data`                            | `CHEST_DIR`  |


### 3. Train models

```bash
# Train all 4 models
python train.py

# Train only ResNet50
python train.py --models ResNet50

# Train ResNet50 and DenseNet121 with custom data path
python train.py --models ResNet50 DenseNet121 --radio-dir /path/to/radiography

# Skip external test sets
python train.py --no-covidx --no-chestx
```

### 4. Predict on a single image

```bash
python predict.py --image path/to/xray.png --model ResNet50
python predict.py --image path/to/xray.png --model ResNet50 --save
```

### 5. Run on Kaggle

This project is fully compatible with Kaggle notebooks. Simply upload the `src/` folder, `config.py`, and `train.py` to a Kaggle notebook with the three datasets attached, then run:

```python
!python train.py
```

## Training Strategy

```
Phase 1 (Feature Extraction)       Phase 2 (Fine-tuning)
┌─────────────────────────┐        ┌─────────────────────────┐
│  Backbone: FROZEN       │        │  Backbone: top 40% OPEN │
│  Head: TRAINABLE        │  ───>  │  Head: TRAINABLE        │
│  LR: 1e-4               │        │  LR: 1e-5               │
│  Epochs: 10             │        │  Epochs: 10             │
└─────────────────────────┘        └─────────────────────────┘
```

- **Baseline CNN**: 25 epochs, no fine-tuning (trained from scratch)
- **ResNet50 / DenseNet121 / EfficientNetB3**: 10 + 10 epochs with ImageNet initialization

## Datasets

1. **COVID-19 Radiography Database** — 4 classes: COVID, Lung Opacity, Normal, Viral Pneumonia
2. **COVIDx CXR-2** — External validation (COVID vs Non-COVID)
3. **NIH ChestX-ray8** — External validation (Normal vs Pneumonia)

## Tech Stack

- **Python 3.8+**
- **TensorFlow / Keras** — model building and training
- **scikit-learn** — metrics, train/test split, class weighting
- **OpenCV** — Grad-CAM heatmap overlay
- **Matplotlib / Seaborn** — visualization

## References

- He et al., "Deep Residual Learning for Image Recognition" (CVPR 2016)
- Huang et al., "Densely Connected Convolutional Networks" (CVPR 2017)
- Tan & Le, "EfficientNet: Rethinking Model Scaling for CNNs" (ICML 2019)
- Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks" (ICCV 2017)
- Wang et al., "COVID-Net: A Tailored Deep CNN Design for Detection of COVID-19" (Scientific Reports 2020)

## License

This project is for educational and research purposes.

## Authors

- Tran Truong Sinh

Industrial University of Ho Chi Minh City — Computer Science — 2025-2026