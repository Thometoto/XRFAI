"""One-dimensional convolutional classifier."""

import numpy as np
import torch
from torch import nn


class ContrastCNN(nn.Module):
    def __init__(self, number_of_elements=87, input_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 12, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(12, 24, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.classifier = nn.Linear(24 * 375, number_of_elements)

    def forward(self, spectra):
        return self.classifier(self.features(spectra).flatten(1))

    def predict_proba(self, spectra, batch_size=128):
        self.eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(spectra), batch_size):
                batch = torch.as_tensor(spectra[start:start + batch_size], dtype=torch.float32)
                outputs.append(self(batch).sigmoid().cpu().numpy())
        return np.concatenate(outputs)
