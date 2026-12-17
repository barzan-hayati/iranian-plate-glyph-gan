"""Small class-conditional GAN for 64x64 grayscale glyphs."""

from __future__ import annotations

import torch
from torch import nn


class ConditionalGlyphGenerator(nn.Module):
    """Generate a glyph from its class ID and a style/noise vector."""

    def __init__(
        self, num_classes: int, latent_dim: int = 128, image_channels: int = 1
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.embedding = nn.Embedding(num_classes, 64)
        self.project = nn.Sequential(
            nn.Linear(latent_dim + 64, 128 * 4 * 4),
            nn.ReLU(True),
        )
        self.upsample = nn.Sequential(
            nn.Unflatten(1, (128, 4, 4)),
            nn.ConvTranspose2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, image_channels, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        features = torch.cat((noise, self.embedding(labels)), dim=1)
        return self.upsample(self.project(features))


class ProjectionGlyphDiscriminator(nn.Module):
    """Judge realism with class projection and predict glyph class."""

    def __init__(self, num_classes: int, image_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(image_channels, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.shared = nn.Linear(128 * 4 * 4, 256)
        self.unconditional = nn.Linear(256, 1)
        self.class_projection = nn.Embedding(num_classes, 256)
        self.classifier = nn.Linear(256, num_classes)

    def forward(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(images).flatten(1)
        hidden = torch.nn.functional.leaky_relu(self.shared(features), 0.2)
        score = self.unconditional(hidden) + (
            hidden * self.class_projection(labels)
        ).sum(1, keepdim=True)
        return score.squeeze(1), self.classifier(hidden)
