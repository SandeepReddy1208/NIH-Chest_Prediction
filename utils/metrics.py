from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


def compute_multilabel_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[float]]:
    """
    Returns mean AUC and list of per-class AUCs. Handles classes with no positives by returning NaN.
    """
    num_classes = y_true.shape[1]
    aucs: list[float] = []
    for i in range(num_classes):
        y_t = y_true[:, i]
        y_p = y_prob[:, i]
        if y_t.sum() == 0 or y_t.sum() == y_t.shape[0]:
            aucs.append(float("nan"))
            continue
        aucs.append(roc_auc_score(y_t, y_p))
    # mean over non-NaN
    valid_aucs = [a for a in aucs if not np.isnan(a)]
    mean_auc = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    return mean_auc, aucs


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x)) 