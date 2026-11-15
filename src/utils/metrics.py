"""Evaluation metrics for Battery Digital Twins and SoC/SoH estimation."""

import numpy as np
from typing import Dict, Any


def compute_estimation_metrics(y_true: np.ndarray, y_pred: np.ndarray, state_name: str = "state") -> Dict[str, float]:
    """Computes RMSE, MAE, Max Absolute Error, and R2 score between true and predicted arrays."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    error = y_pred - y_true
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    max_err = float(np.max(np.abs(error)))

    # R2 calculation
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    ss_res = np.sum(error ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    return {
        f"{state_name}_rmse": rmse,
        f"{state_name}_mae": mae,
        f"{state_name}_max_error": max_err,
        f"{state_name}_r2": r2
    }


def compute_knee_point_error(true_cycle: int, pred_cycle: int) -> Dict[str, int]:
    """Computes cycle discrepancy in non-linear knee point identification."""
    cycle_diff = pred_cycle - true_cycle
    return {
        "true_knee_cycle": true_cycle,
        "pred_knee_cycle": pred_cycle,
        "absolute_cycle_error": abs(cycle_diff),
        "signed_cycle_error": cycle_diff
    }
