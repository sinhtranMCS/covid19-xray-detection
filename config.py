"""
Central configuration for the COVID-19 X-ray Detection project.
Override paths via environment variables or CLI arguments.
"""

import os

SEED = 8

# --- Image & Training ---
IMG_SIZE = (300, 300)
BATCH_SIZE = 32
NUM_CLASSES = 4
CLASS_NAMES = ["COVID", "Lung_Opacity", "Normal", "Viral Pneumonia"]

LABEL2IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX2LABEL = {i: name for name, i in LABEL2IDX.items()}

# --- Training hyperparameters ---
LEARNING_RATE_PHASE1 = 1e-4
LEARNING_RATE_PHASE2 = 1e-5
EPOCHS_BASELINE = 25
EPOCHS_PHASE1 = 10
EPOCHS_PHASE2 = 10
EARLY_STOP_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.2
MIN_LR = 1e-6
FINETUNE_RATIO = 0.6

# --- Dataset paths (Kaggle defaults, override for local) ---
BASE_RADIO_DIR = os.environ.get(
    "RADIO_DIR",
    "/kaggle/input/covid19-radiography-dataset/"
    "COVID-19_Radiography_Dataset/COVID-19_Radiography_Dataset",
)
BASE_COVIDX_DIR = os.environ.get("COVIDX_DIR", "/kaggle/input/covidx-cxr2")
BASE_CHEST_DIR = os.environ.get("CHEST_DIR", "/kaggle/input/data")

USE_COVIDX = True
USE_CHESTX = True

# --- Output ---
CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "checkpoints")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
