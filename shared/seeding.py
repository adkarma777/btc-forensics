"""
shared/seeding.py
-----------------
Random-seed helper shared by Mode A and Mode B. Moved verbatim from src/baselines.py
(set_seed) in migration Phase 2. NOTE: mode_a_elliptic/temporal_split.py keeps its own
stricter set_seed (it also sets cudnn flags); not consolidated, to avoid behavior changes.
"""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
