"""A small Vision Transformer adapted to a one-dimensional XRF spectrum."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class SpectrumViT(nn.Module):
    """Learn local patches and the relationships between their energy positions."""

    input_bins = 1501
    patch_size = 20
    stride = 15

    def __init__(self, number_of_elements=87):
        super().__init__()
        width = 48
        patches = 1 + math.ceil((self.input_bins - self.patch_size) / self.stride)
        self.padding = (patches - 1) * self.stride + self.patch_size - self.input_bins
        self.embedding = nn.Linear(self.patch_size, width)
        self.position = nn.Embedding(patches, width)
        nn.init.trunc_normal_(self.position.weight, std=.02)
        self.encoder = nn.Sequential(
            *(nn.TransformerEncoderLayer(
                d_model=width, nhead=4, dim_feedforward=2 * width,
                activation="gelu", batch_first=True, norm_first=True,
            ) for _ in range(2)),
            nn.LayerNorm(width),
        )
        # Keep each patch's absolute energy position in the multi-label head.
        self.classifier = nn.Linear(patches * width, number_of_elements)

    def forward(self, spectra):
        if spectra.ndim != 3 or spectra.shape[1:] != (1, self.input_bins):
            raise ValueError("Expected spectra shaped (batch, 1, 1501).")
        bins = F.pad(spectra[:, 0], (0, self.padding))
        patches = bins.unfold(-1, self.patch_size, self.stride)
        tokens = self.embedding(patches) + self.position.weight
        return self.classifier(self.encoder(tokens).flatten(1))

    def predict_proba(self, spectra, batch_size=128):
        self.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(spectra), batch_size):
                batch = torch.as_tensor(spectra[start:start + batch_size], dtype=torch.float32)
                outputs.append(self(batch).sigmoid().cpu().numpy())
        return np.concatenate(outputs)
