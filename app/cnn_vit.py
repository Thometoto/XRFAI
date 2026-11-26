"""CNN feature extractor followed by a one-dimensional Transformer."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CNNViT(nn.Module):
    def __init__(self, number_of_elements=87):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 12, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(12, 24, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )

        self.embedding = nn.Linear(96, 48)
        self.position = nn.Embedding(94, 48)
        nn.init.trunc_normal_(self.position.weight, std=0.02)

        self.encoder = nn.Sequential(
            nn.TransformerEncoderLayer(
                d_model=48, nhead=4, dim_feedforward=96,
                activation="gelu", batch_first=True, norm_first=True,
            ),
            nn.TransformerEncoderLayer(
                d_model=48, nhead=4, dim_feedforward=96,
                activation="gelu", batch_first=True, norm_first=True,
            ),
            nn.LayerNorm(48),
        )

        self.classifier = nn.Linear(94 * 48, number_of_elements)

    def tokens(self, features):
        # Pad 375 energy positions to 376, then group four adjacent positions.
        features = F.pad(features, (0, 1)).transpose(1, 2)
        patches = features.reshape(features.shape[0], 94, 96)
        return self.embedding(patches) + self.position.weight

    def forward(self, spectra):
        features = self.features(spectra)
        tokens = self.tokens(features)
        encoded = self.encoder(tokens)
        return self.classifier(encoded.flatten(1))

    def predict_proba(self, spectra, batch_size=128):
        self.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(spectra), batch_size):
                batch = torch.as_tensor(spectra[start:start + batch_size], dtype=torch.float32)
                outputs.append(self(batch).sigmoid().cpu().numpy())
        return np.concatenate(outputs)
