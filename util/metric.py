"""Depth metrics for one evaluation batch, in meters."""

import torch


def depth_metrics(prediction, target):
    if prediction.shape != target.shape:
        raise ValueError(f"Depth map shapes differ: {prediction.shape} and {target.shape}")
    valid = target > 1e-3
    if not valid.any():
        return None
    prediction = prediction[valid].clamp(1e-6, 100)
    target = target[valid].clamp(1e-6, 100)
    if torch.isnan(prediction).any():
        raise ValueError("NaN prediction at a pixel with valid ground-truth depth")

    error = prediction - target
    squared_error = error.square()
    ratio = torch.maximum(prediction / target, target / prediction)
    return {
        "RMSE": squared_error.mean().sqrt().item(),
        "AbsRel": (error.abs() / target).mean().item(),
        "SqRel": (squared_error / target).mean().item(),
        "δ25%": (ratio < 1.25).float().mean().item(),
        "δ56%": (ratio < 1.25 ** 2).float().mean().item(),
        "δ95%": (ratio < 1.25 ** 3).float().mean().item(),
    }
