"""Shared raw-count loss and gradient checks for both training entry points."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F


def validate_labels(labels):
    if not torch.isfinite(labels).all() or (labels < 0).any():
        raise ValueError("Labels must be finite, nonnegative stored counts.")


def checked_mse_loss(predictions, labels, *, phase):
    """Keep shape mismatches from silently broadcasting in MSE."""
    if predictions.shape != labels.shape:
        raise ValueError(f"Prediction shape {predictions.shape} != label shape {labels.shape}")
    loss = F.mse_loss(predictions, labels)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{phase} loss is NaN or Inf.")
    return loss


def check_gradients(model):
    if any(p.grad is not None and not torch.isfinite(p.grad).all()
           for p in model.parameters() if p.requires_grad):
        raise FloatingPointError("Training gradients contain NaN or Inf.")


def validate_loss_config(scales, weights=None):
    """Return effective weights without normalizing their sum."""
    if not len(scales) or any(not np.isfinite(s) or s < 1 for s in scales):
        raise ValueError("--loss-scales requires finite values >= 1.")
    if weights is None:
        return [1.0] * len(scales)
    if len(weights) != len(scales):
        raise ValueError("--loss-weights must have one value per scale.")
    if any(not np.isfinite(w) or w < 0 for w in weights) or not any(weights):
        raise ValueError("--loss-weights must be finite, nonnegative and not all zero.")
    return weights


def _coordinates(coords):
    if torch.is_tensor(coords):
        coords = coords.detach().cpu().numpy()
    xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Expected finite, nonempty coords of shape (N, 2).")
    return xy


def estimate_pitch(coords):
    xy = _coordinates(coords)
    if len(xy) < 2:
        raise ValueError("Estimating spot pitch requires at least two spots.")
    pitch = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Spot pitch must be finite and positive. Check for duplicate coordinates.")
    return pitch


def compute_spatial_bins(coords, scale, *, pitch=None):
    """Assign contiguous IDs to occupied cells anchored at the slide minimum."""
    validate_loss_config([scale])
    xy = _coordinates(coords)
    if scale == 1 or len(xy) == 1:
        return np.arange(len(xy), dtype=np.int64)
    if pitch is None:
        pitch = estimate_pitch(xy)
    cells = np.floor((xy - xy.min(axis=0)) / (scale * pitch)).astype(np.int64)
    return np.unique(cells, axis=0, return_inverse=True)[1].reshape(-1)


def _binned_mse(predictions, labels, bin_ids):
    ids = torch.as_tensor(bin_ids, device=predictions.device, dtype=torch.long)
    counts = predictions.new_tensor(np.bincount(bin_ids)).unsqueeze(1)

    def means(values):
        sums = values.new_zeros((len(counts), values.shape[1])).index_add(0, ids, values)
        return sums / counts

    errors = (means(predictions) - means(labels)).square().mean(dim=1, keepdim=True)
    return (errors * counts).sum() / len(predictions)


def checked_multires_mse_loss(predictions, labels, coords, scales, weights=None, *, phase):
    """Weighted raw-count MSE over spatial resolutions of one slide."""
    weights = validate_loss_config(scales, weights)
    if predictions.ndim != 2 or predictions.shape != labels.shape:
        raise ValueError("Predictions and labels must have matching (N, G) shapes.")
    xy = _coordinates(coords)
    if len(xy) != len(predictions):
        raise ValueError("Expected one coordinate pair per prediction.")
    if len(scales) == 1 and scales[0] == 1 and weights[0] == 1:
        return checked_mse_loss(predictions, labels, phase=phase)

    pitch = estimate_pitch(xy) if len(xy) > 1 and max(scales) > 1 else None
    loss = predictions.new_zeros(())
    for scale, weight in zip(scales, weights):
        if scale == 1 or len(xy) == 1:
            term = F.mse_loss(predictions, labels)
        else:
            ids = compute_spatial_bins(xy, scale, pitch=pitch)
            term = _binned_mse(predictions, labels, ids)
        loss = loss + weight * term
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{phase} loss is NaN or Inf.")
    return loss
