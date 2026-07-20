# U-Net - PyTorch Image Segmentation

A clean, fully-typed PyTorch implementation of the [U-Net architecture](https://arxiv.org/abs/1505.04597) (Ronneberger et al., 2015) for binary image segmentation.

Trains out-of-the-box on the **Oxford-IIIT Pet Dataset**, segmenting foreground (pet) from background.

**Sample Results:**<br>
<p align="center">
  <img src="misc/p1.png" alt="sample_result_0" width="45%">
  <img src="misc/p2.png" alt="sample_result_1" width="45%">
</p>

## Architecture

**Original** <br>
<p align="center">
  <img src="misc/unet.png" alt="unet" width="45%">
</p>

**Implemented**

```
Input (B, 3, 256, 256)
  │
  ├─ Encoder ────────────────────── Skip connections ───┐
  │   Conv3×3 → BN → ReLU  (×2)  →  MaxPool2d           │
  │   64 → 128 → 256 → 512 channels                     │
  │                                                     │
  ├─ Bottleneck                                         │
  │   512 → 1024 channels                               │
  │                                                     │
  └─ Decoder ◄──────────── Concatenate skip features ◄──┘
      ConvTranspose2d (upsample) → Concat → Conv3×3 → BN → ReLU (×2)
      1024 → 512 → 256 → 128 → 64 channels
      │
      └─ 1×1 Conv → Output (B, 1, 256, 256)
```

Supports both `padding=1` (modern — preserves spatial dims) and `padding=0` (original paper — uses center-cropped skip connections).

## Project Structure

| File | Description |
|---|---|
| `model.py` | `UNet` and `DoubleConv` modules |
| `dataset.py` | Oxford-IIIT Pet dataset wrapper with train/val/test splitting |
| `train.py` | Training loop with validation and best-model checkpointing |
| `evaluate.py` | Test-set evaluation and side-by-side prediction visualizations |
| `utils.py` | Checkpoint I/O and segmentation metrics (Dice, IoU, accuracy) |

| Directory | Description |
|---|---|
| `data/` | Auto-downloaded Oxford-IIIT Pet dataset |
| `checkpoints/` | Saved model weights (auto-created during training) |
| `results/` | Side-by-side prediction images (created by `evaluate.py --save_imgs`) |

## Setup

### With `uv` (recommended)

```bash
# Create a virtual environment with Python 3.12
uv venv --python 3.12
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# Install dependencies from pyproject.toml
uv sync
```

### With pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision tqdm pillow
```

## Usage

### Training

```bash
python train.py --epochs 20 --batch_size 16 --learning_rate 1e-4
```

The Oxford-IIIT Pet dataset is automatically downloaded on the first run. The `trainval` split is divided into **85 % training** and **15 % validation**; the best model (by validation Dice score) is saved to `checkpoints/best_model.pth`.

<details>
<summary>All training arguments</summary>

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data/` | Dataset download directory |
| `--epochs` | `20` | Number of training epochs |
| `--batch_size` | `16` | Mini-batch size |
| `--learning_rate` | `1e-4` | Adam learning rate |
| `--num_workers` | `4` | DataLoader worker processes |

</details>

### Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best_model.pth --save_imgs --save_dir results/
```

Prints Dice score, IoU, and pixel accuracy on the **test** set. With `--save_imgs`, saves side-by-side composites: `Input | Ground Truth | Prediction`.

<details>
<summary>All evaluation arguments</summary>

| Argument | Default | Description |
|---|---|---|
| `--data_dir` | `data/` | Dataset directory |
| `--checkpoint` | `checkpoints/best_model.pth` | Path to model checkpoint |
| `--batch_size` | `16` | Mini-batch size |
| `--num_workers` | `4` | DataLoader worker processes |
| `--save_imgs` | *(flag)* | Save comparison images |
| `--save_dir` | `results/` | Output directory for images |

</details>

### Model API

```python
from model import UNet

# Modern (preserves spatial dimensions)
model = UNet(in_channels=3, out_channels=1, padding=1)

# Original paper (572×572 input → 388×388 output)
model = UNet(in_channels=1, out_channels=1, padding=0)
```

## References

- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
