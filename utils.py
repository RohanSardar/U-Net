"""Utility helpers for checkpointing and segmentation metrics.

Provides functions shared across the training and evaluation scripts:
save/load model checkpoints and compute standard binary segmentation
metrics (Dice score, IoU, pixel accuracy).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Any


def save_checkpoint(
    state: dict[str, Any], filename: str = "checkpoint.pth.tar"
) -> None:
    """Serialize a training checkpoint to disk.

    Args:
        state: Dictionary containing at minimum "state_dict" (model
            weights) and optionally "optimizer" (optimizer state).
        filename: Destination file path.
    """
    print(f"=> Saving checkpoint to {filename}")
    torch.save(state, filename)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: optim.Optimizer | None = None,
    map_location: str | torch.device | None = None,
) -> None:
    """Restore model (and optionally optimizer) state from a checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint file.
        model: The model whose weights will be loaded.
        optimizer: If provided and the checkpoint contains an
            "optimizer" key, the optimizer state is also restored.
        map_location: Passed to torch.load to control device
            placement (e.g. "cpu" to load a GPU checkpoint on CPU).
    """
    print(f"=> Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path, map_location=map_location, weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])


def calculate_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-8,
) -> tuple[float, float, float]:
    """Compute binary segmentation metrics.

    All three metrics are computed over the entire mini-batch (micro
    averaging).

    Args:
        preds: Sigmoid-activated predictions, shape (B, 1, H, W).
        targets: Ground-truth binary masks, shape (B, 1, H, W).
        threshold: Decision boundary for converting probabilities to
            binary predictions.
        smooth: Laplace smoothing term to avoid division by zero.

    Returns:
        A (dice, iou, pixel_accuracy) tuple of Python floats.
    """
    preds_bin = (preds > threshold).float()

    # Flatten to 1-D for simple element-wise operations.
    preds_flat = preds_bin.view(-1)
    targets_flat = targets.view(-1)

    intersection = (preds_flat * targets_flat).sum()
    union = preds_flat.sum() + targets_flat.sum() - intersection

    dice = (2.0 * intersection + smooth) / (
        preds_flat.sum() + targets_flat.sum() + smooth
    )
    iou = (intersection + smooth) / (union + smooth)

    correct = (preds_flat == targets_flat).sum()
    pixel_accuracy = correct / targets_flat.numel()

    return dice.item(), iou.item(), pixel_accuracy.item()