from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPO / "experiments"
# Decision (code): prod's MI-vs-NORM run; its saved split is how evaluation proves no patient leakage.
PROD_EXPERIMENT = EXPERIMENTS / "E00_mi_vs_norm_prod"
KAGGLE_SLUG = "khyeh0719/ptb-xl-dataset"

SEED = 42
NUM_LEADS = 12
FS = 100
INPUT_LENGTH = 1000
EMBEDDING_DIM = 128

BATCH_SIZE = 64
EPOCHS = 50
PATIENCE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
REDUCE_LR_PATIENCE = 4
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6


def set_determinism(seed: int = SEED) -> None:
    import torch

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def device():
    import torch

    # is_available() can be True with zero visible devices (empty CUDA_VISIBLE_DEVICES on Windows).
    return torch.device("cuda" if torch.cuda.is_available() and torch.cuda.device_count() else "cpu")
