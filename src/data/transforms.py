"""Spatial preprocessing and consistent clip-level data augmentation."""
from __future__ import annotations

import random

import torch
import torch.nn.functional as F


class VideoClipTransform:
    """Resize, optionally augment (spatially), and normalize a video clip.

    Input tensor:  (T, H, W, C) uint8 RGB.
    Output tensor: (C, T, image_size, image_size) float32.
    """

    def __init__(
        self,
        image_size: int = 112,
        mean: list[float] | tuple[float, ...] | None = None,
        std: list[float] | tuple[float, ...] | None = None,
        augment: bool = False,
        horizontal_flip_prob: float = 0.5,
        brightness_jitter: float = 0.15,
        contrast_jitter: float = 0.15,
    ) -> None:
        self.image_size = int(image_size)
        self.mean = torch.tensor(mean or [0.43216, 0.394666, 0.37645], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std or [0.22803, 0.22145, 0.216989], dtype=torch.float32).view(1, 3, 1, 1)
        self.augment = bool(augment)
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.brightness_jitter = float(brightness_jitter)
        self.contrast_jitter = float(contrast_jitter)

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        # (T, H, W, C) -> (T, C, H, W) float32 in [0, 1]
        clip = frames.permute(0, 3, 1, 2).float() / 255.0

        clip = F.interpolate(
            clip,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )

        if self.augment:
            # Flip horizontal espacial consistente en todos los frames (sin invertir el tiempo)
            if random.random() < self.horizontal_flip_prob:
                clip = clip.flip(-1)

            # Ajuste ligero de contraste y brillo consistente en todo el clip
            if self.contrast_jitter > 0 or self.brightness_jitter > 0:
                alpha = 1.0 + random.uniform(-self.contrast_jitter, self.contrast_jitter)
                beta = random.uniform(-self.brightness_jitter, self.brightness_jitter)
                clip = torch.clamp(clip * alpha + beta, 0.0, 1.0)

        clip = (clip - self.mean) / self.std
        # (T, C, H, W) -> (C, T, H, W)
        return clip.permute(1, 0, 2, 3).contiguous()
