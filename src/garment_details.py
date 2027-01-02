"""Extra crop measurements for the scratch ViT's learned search projection."""

import math

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


DETAIL_WIDTH = 4 * 5 * 4 * 2 + 6 * 4 * 4 + 17


def garment_details(images: list[Image.Image]) -> torch.Tensor:
    """Measure the original RGB crop once, before resizing or mirroring for ViT."""
    thumbnails = np.stack([
        np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR)) for image in images
    ])
    rgb = torch.from_numpy(thumbnails).float().permute(0, 3, 1, 2) / 255
    red, green, blue = rgb.unbind(1)
    gray = 0.299 * red + 0.587 * green + 0.114 * blue

    # Short and long edges capture different patterns, from fine stripes to seams.
    blocks = []
    for scale in (1, 2, 4, 8):
        level = F.avg_pool2d(gray[:, None], scale)
        dx = (level[:, :, 1:-1, 2:] - level[:, :, 1:-1, :-2]).abs()
        dy = (level[:, :, 2:, 1:-1] - level[:, :, :-2, 1:-1]).abs()
        magnitude = torch.sqrt(dx.square() + dy.square())
        edges = torch.cat([dx, dy, magnitude, magnitude.sqrt(), (dx - dy).abs()], dim=1)
        blocks.append(F.adaptive_avg_pool2d(edges, (4, 2)).flatten(1))

    colors = torch.stack([red, green, blue, gray, red - green, blue - (red + green) / 2], dim=1)
    blocks.append(F.avg_pool2d(colors, 16).flatten(1))

    # Nearby aspect ratios activate overlapping bins even across a bin boundary.
    ratios = torch.tensor([math.log(image.width / image.height) for image in images])
    offsets = (ratios[:, None] - torch.linspace(-1.6, 1.6, 17)) / 0.25
    blocks.append(torch.exp(-0.5 * offsets.square()))
    return torch.cat(blocks, dim=1)
