"""U-Net model architecture.

Implements the U-Net convolutional network for semantic segmentation as
described in Ronneberger et al. (2015), "U-Net: Convolutional Networks for
Biomedical Image Segmentation" (https://arxiv.org/abs/1505.04597).
"""

import torch
import torch.nn as nn

# Default encoder channel progression: 64 -> 128 -> 256 -> 512.
DEFAULT_FEATURES: tuple[int, ...] = (64, 128, 256, 512)


class DoubleConv(nn.Module):
    """Two consecutive (Conv2d -> BatchNorm2d -> ReLU) blocks.

    This is the fundamental building block used in every level of the
    encoder, decoder, and bottleneck of the U-Net.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        padding: Spatial padding applied to each 3x3 convolution.
            Use 1 to preserve spatial dimensions (modern default)
            or 0 to reproduce the original paper's behavior.
    """

    def __init__(self, in_channels: int, out_channels: int, padding: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, padding=padding, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=padding, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    """U-Net encoder-decoder architecture for semantic segmentation.

    Args:
        in_channels: Number of input image channels (e.g. 3 for RGB).
        out_channels: Number of output segmentation classes (1 for
            binary segmentation with BCEWithLogitsLoss).
        features: Channel counts for each encoder level. Defaults to
            (64, 128, 256, 512). The bottleneck automatically uses
            features[-1] * 2 channels.
        padding: Convolution padding. 1 preserves spatial dims
            (modern); 0 reproduces the original paper (output is
            spatially smaller than input).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        features: tuple[int, ...] | None = None,
        padding: int = 1,
    ) -> None:
        super().__init__()

        if features is None:
            features = DEFAULT_FEATURES

        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        ch = in_channels
        for feature in features:
            self.downs.append(DoubleConv(ch, feature, padding=padding))
            ch = feature

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2, padding=padding)

        # Decoder
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.ups.append(DoubleConv(feature * 2, feature, padding=padding))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    # Helpers
    @staticmethod
    def center_crop(tensor: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
        """Center-crop a tensor to match target_shape spatially.

        Used when padding=0 to align the (larger) skip connection
        with the (smaller) up-sampled decoder feature map, exactly as
        described in the original paper.

        Args:
            tensor: Skip-connection tensor to crop, shape (B, C, H, W).
            target_shape: Desired output shape (B, C, H_t, W_t).

        Returns:
            Center-cropped view of tensor with spatial size (H_t, W_t).
        """
        _, _, h_target, w_target = target_shape
        _, _, h_skip, w_skip = tensor.shape

        dy = (h_skip - h_target) // 2
        dx = (w_skip - w_target) // 2

        return tensor[:, :, dy : dy + h_target, dx : dx + w_target]

    # Forward
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass through the U-Net.

        Args:
            x: Input tensor of shape (B, in_channels, H, W).

        Returns:
            Raw (pre-sigmoid) logits of shape (B, out_channels, H', W').
            When padding=1 and the input spatial dims are divisible by
            16, H' == H and W' == W.
        """
        skip_connections: list[torch.Tensor] = []

        # Encoder
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Decoder
        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)  # upsample
            skip = skip_connections[idx // 2]

            # When padding=0 the skip connection is larger than x;
            # when padding=1 they may still differ by 1 px if the
            # input size isn't divisible by 16.
            if x.shape != skip.shape:
                skip = self.center_crop(skip, x.shape)

            x = self.ups[idx + 1](torch.cat((skip, x), dim=1))

        return self.final_conv(x)


def test() -> None:
    """Smoke-test both padded and unpadded forward passes."""
    # Test with padding=1 (modern behavior — preserves spatial dims)
    x = torch.randn((3, 1, 160, 160))
    model = UNet(in_channels=1, out_channels=1, padding=1)
    preds = model(x)
    assert preds.shape == x.shape, f"Padded forward failed: {preds.shape} != {x.shape}"

    # Test with padding=0 (original paper — 572×572 → 388×388)
    x = torch.randn((3, 1, 572, 572))
    model_no_pad = UNet(in_channels=1, out_channels=1, padding=0)
    preds_no_pad = model_no_pad(x)
    assert preds_no_pad.shape == (
        3,
        1,
        388,
        388,
    ), f"Unpadded forward failed: {preds_no_pad.shape}"

    print("All model architecture tests passed!")


if __name__ == "__main__":
    test()