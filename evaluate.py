"""U-Net evaluation and inference script.

Loads a trained UNet checkpoint, evaluates it on the test split of the
Oxford-IIIT Pet dataset, and optionally saves side-by-side comparison
images (input | ground truth | prediction).

Usage:
    python evaluate.py --checkpoint best_model.pth --save_imgs --save_dir results/
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image, ImageDraw
from tqdm import tqdm
from model import UNet
from dataset import get_loaders
from utils import load_checkpoint, calculate_metrics


def save_predictions_as_imgs(
    loader: DataLoader,
    model: nn.Module,
    folder: str = "saved_images/",
    device: torch.device | str = "cuda",
    max_images: int = 20,
) -> None:
    """Save side-by-side comparison images: Input │ Ground Truth │ Prediction.

    Args:
        loader: Data loader to draw samples from.
        model: Trained segmentation model.
        folder: Directory where composite images will be saved.
        device: Device the model lives on.
        max_images: Maximum number of comparison images to save.
    """
    os.makedirs(folder, exist_ok=True)
    model.eval()

    saved = 0

    # Inverse of the ImageNet normalization applied during preprocessing.
    inv_normalize = transforms.Normalize(
        mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
        std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    )

    with torch.no_grad():
        for x, y in loader:
            if saved >= max_images:
                break

            x = x.to(device)
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()

            for i in range(x.shape[0]):
                if saved >= max_images:
                    break

                img_t = inv_normalize(x[i]).cpu().clamp(0, 1)
                pred_t = preds[i].cpu()
                target_t = y[i].cpu()

                # Convert to PIL images.
                to_pil = transforms.ToPILImage()
                img_pil = to_pil(img_t)
                pred_pil = to_pil(pred_t).convert("RGB")
                target_pil = to_pil(target_t).convert("RGB")

                # Compose side-by-side: Input | GT | Pred
                w, h = img_pil.size
                composite = Image.new("RGB", (w * 3, h))
                composite.paste(img_pil, (0, 0))
                composite.paste(target_pil, (w, 0))
                composite.paste(pred_pil, (w * 2, 0))

                # Initialize ImageDraw to add labels
                draw = ImageDraw.Draw(composite)

                # Add text with a black outline for visibility on any background
                draw.text(
                    (10, 10),
                    "Original",
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
                draw.text(
                    (w + 10, 10),
                    "Ground Truth",
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )
                draw.text(
                    (w * 2 + 10, 10),
                    "Predicted",
                    fill="white",
                    stroke_width=2,
                    stroke_fill="black",
                )

                composite.save(os.path.join(folder, f"pred_{saved:03d}.png"))
                saved += 1

    print(f"Saved {saved} comparison images to {folder}")


@torch.no_grad()
def evaluate_model(
    loader: DataLoader,
    model: nn.Module,
    device: torch.device | str,
) -> None:
    """Evaluate the model and print aggregate test-set metrics.

    Args:
        loader: Test data loader.
        model: Trained segmentation model.
        device: Device the model lives on.
    """
    model.eval()
    loop = tqdm(loader, desc="Evaluating")

    total_dice = 0.0
    total_iou = 0.0
    total_acc = 0.0

    for x, y in loop:
        x = x.to(device)
        y = y.to(device)

        preds_sig = torch.sigmoid(model(x))
        dice, iou, acc = calculate_metrics(preds_sig, y)

        total_dice += dice
        total_iou += iou
        total_acc += acc

    n = len(loader)

    print("Final Test Statistics...")
    print(f"Mean Dice Score : {total_dice / n:.4f}")
    print(f"Mean IoU        : {total_iou / n:.4f}")
    print(f"Pixel Accuracy  : {total_acc / n:.4f}\n")


def main(args: argparse.Namespace) -> None:
    """Load a checkpoint and evaluate on the test set."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Only the test loader is needed for evaluation.
    _, _, test_loader = get_loaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = UNet(in_channels=3, out_channels=1, padding=1).to(device)

    if os.path.exists(args.checkpoint):
        load_checkpoint(args.checkpoint, model, map_location=device)
    else:
        print(
            f"WARNING: Checkpoint '{args.checkpoint}' not found. "
            "Evaluating randomly initialized model."
        )

    evaluate_model(test_loader, model, device)

    if args.save_imgs:
        save_predictions_as_imgs(
            test_loader,
            model,
            folder=args.save_dir,
            device=device,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained U-Net on the Oxford-IIIT Pet test set.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/",
        help="directory for the Oxford Pet dataset (default: data/)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="path to model checkpoint (default: checkpoints/best_model.pth)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="mini-batch size (default: 16)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="number of DataLoader workers (default: 4)",
    )
    parser.add_argument(
        "--save_imgs",
        action="store_true",
        help="save side-by-side prediction images",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="results/",
        help="directory for saved images (default: results/)",
    )

    main(parser.parse_args())