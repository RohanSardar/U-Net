"""Oxford-IIIT Pet dataset utilities for binary segmentation.

Wraps torchvision.datasets.OxfordIIITPet and provides a convenience
function (get_loaders) that returns ready-to-use DataLoader instances
with a proper train / validation / test split.

Mask mapping:
    The Oxford-IIIT Pet segmentation masks contain three classes:
        1 - Foreground (pet)
        2 - Background
        3 - Not classified / border

    This module maps class 1 -> 1.0 (foreground) and everything else
    to 0.0, producing a binary segmentation task.
"""

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.datasets import OxfordIIITPet
from torchvision import transforms


class PetDataset(Dataset):
    """Binary segmentation dataset built on top of Oxford-IIIT Pet.

    Each sample returns an (image, mask) pair where the mask is a
    single-channel float32 tensor with foreground pixels set to 1.0
    and everything else to 0.0.

    Args:
        root: Root directory where the dataset is (or will be)
            downloaded.
        split: "trainval" or "test", forwarded to OxfordIIITPet.
        transform: Transformations applied to the image only.
            Mask resizing uses nearest-neighbor interpolation
            regardless of this argument.
    """

    def __init__(
        self,
        root: str,
        split: str = "trainval",
        transform: transforms.Compose | None = None,
    ) -> None:
        self.dataset = OxfordIIITPet(
            root=root,
            split=split,
            target_types="segmentation",
            download=True,
        )
        self.transform = transform

        # Masks must use nearest-neighbor interpolation to avoid
        # creating spurious fractional class labels.
        self.mask_transform = transforms.Compose(
            [
                transforms.Resize(
                    (256, 256),
                    interpolation=transforms.InterpolationMode.NEAREST,
                ),
                transforms.PILToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.dataset[idx]

        if self.transform is not None:
            image = self.transform(image)

        mask = self.mask_transform(mask)

        # Map: foreground (class 1) → 1.0, background + border → 0.0
        mask = mask.to(torch.float32)
        mask = torch.where(mask == 1, 1.0, 0.0)

        return image, mask


def get_loaders(
    root_dir: str,
    batch_size: int = 16,
    val_split: float = 0.15,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and test data loaders.

    The trainval split from the Oxford-IIIT Pet dataset is further
    divided into training and validation subsets (controlled by
    val_split). The official test split is kept entirely separate
    for final evaluation.

    Args:
        root_dir: Path where the dataset will be downloaded / stored.
        batch_size: Mini-batch size for all three loaders.
        val_split: Fraction of trainval to reserve for validation
            (default 0.15, i.e. 85% train / 15% val).
        num_workers: Number of subprocesses for data loading.
        pin_memory: If True, pin tensors in page-locked memory
            (faster host-to-device transfer on CUDA).
        seed: Random seed for the train/val split to ensure
            reproducibility.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    trainval_ds = PetDataset(root=root_dir, split="trainval", transform=transform)
    test_ds = PetDataset(root=root_dir, split="test", transform=transform)

    # Split trainval into train and validation subsets.
    val_size = int(len(trainval_ds) * val_split)
    train_size = len(trainval_ds) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(
        trainval_ds, [train_size, val_size], generator=generator
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader