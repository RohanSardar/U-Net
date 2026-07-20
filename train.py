"""U-Net training script for binary segmentation.

Trains a UNet on the Oxford-IIIT Pet dataset using BCEWithLogitsLoss.
The best model (by validation Dice score) is automatically
checkpointed to disk.

Usage:
    python train.py --epochs 20 --batch_size 16 --learning_rate 1e-4
"""

import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import UNet
from dataset import get_loaders
from utils import save_checkpoint, calculate_metrics


def train_epoch(
    loader: DataLoader,
    model: nn.Module,
    optimizer: optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Train the model for a single epoch.

    Args:
        loader: Training data loader.
        model: The segmentation model.
        optimizer: Optimizer instance.
        loss_fn: Loss function (expects raw logits).
        device: Device to run on.

    Returns:
        (avg_loss, avg_dice, avg_iou) averaged over all batches.
    """
    model.train()
    loop = tqdm(loader, desc="Training")

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    for data, targets in loop:
        data = data.to(device)
        targets = targets.to(device)

        # Forward
        predictions = model(data)
        loss = loss_fn(predictions, targets)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics (predictions need sigmoid before thresholding)
        with torch.no_grad():
            preds_sig = torch.sigmoid(predictions)
            dice, iou, _ = calculate_metrics(preds_sig, targets)

        total_loss += loss.item()
        total_dice += dice
        total_iou += iou

        loop.set_postfix(loss=f"{loss.item():.4f}", dice=f"{dice:.4f}")

    n = len(loader)
    return total_loss / n, total_dice / n, total_iou / n


@torch.no_grad()
def validate(
    loader: DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate the model on the validation set.

    Args:
        loader: Validation data loader.
        model: The segmentation model.
        loss_fn: Loss function (expects raw logits).
        device: Device to run on.

    Returns:
        (avg_loss, avg_dice, avg_iou) averaged over all batches.
    """
    model.eval()
    loop = tqdm(loader, desc="Validation")

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0

    for data, targets in loop:
        data = data.to(device)
        targets = targets.to(device)

        predictions = model(data)
        loss = loss_fn(predictions, targets)

        preds_sig = torch.sigmoid(predictions)
        dice, iou, _ = calculate_metrics(preds_sig, targets)

        total_loss += loss.item()
        total_dice += dice
        total_iou += iou

    n = len(loader)
    avg_loss = total_loss / n
    avg_dice = total_dice / n
    avg_iou = total_iou / n

    print(
        f"  Validation - Loss: {avg_loss:.4f} | Dice: {avg_dice:.4f} | IoU: {avg_iou:.4f}"
    )
    return avg_loss, avg_dice, avg_iou


def main(args: argparse.Namespace) -> None:
    """Set up data, model, and optimizer, then run the training loop.

    The best model checkpoint (by validation Dice) is saved to
    best_model.pth.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs("checkpoints", exist_ok=True)

    train_loader, val_loader, _ = get_loaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = UNet(in_channels=3, out_channels=1, padding=1).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_dice = 0.0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss, train_dice, train_iou = train_epoch(
            train_loader,
            model,
            optimizer,
            loss_fn,
            device,
        )

        val_loss, val_dice, val_iou = validate(
            val_loader,
            model,
            loss_fn,
            device,
        )

        # Checkpoint the best model by validation Dice score.
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            checkpoint = {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            save_checkpoint(checkpoint, filename="checkpoints/best_model.pth")

    print(f"\nTraining complete. Best validation Dice: {best_val_dice:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a U-Net model on the Oxford-IIIT Pet dataset.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/",
        help="directory for the Oxford Pet dataset (default: data/)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="number of training epochs (default: 20)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="mini-batch size (default: 16)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Adam learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="number of DataLoader workers (default: 4)",
    )

    main(parser.parse_args())
