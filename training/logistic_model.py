"""Multilabel logistic regression trained with SGD.

Inputs are 2D arrays already preprocessed with log1p and per-spectrum max.
Output columns follow the columns of the labels supplied to fit.
"""

import numpy as np
from sklearn.linear_model import SGDClassifier


class LogisticModel:
    def __init__(self, learning_rate=0.01, alpha=0.0001, seed=42):
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.seed = seed
        self.classifiers = []

    def fit(self, spectra, labels, epochs=20, batch_size=64):
        """Create one classifier per element and train on the supplied spectra."""
        self.classifiers = []
        positives = labels.sum(axis=0)
        negatives = len(labels) - positives
        if np.any(positives == 0) or np.any(negatives == 0):
            raise ValueError("Each element needs positive and negative training examples.")

        for column in range(labels.shape[1]):
            weights = {
                0: len(labels) / (2 * negatives[column]),
                1: len(labels) / (2 * positives[column]),
            }
            classifier = SGDClassifier(
                loss="log_loss",
                learning_rate="constant",
                eta0=self.learning_rate,
                alpha=self.alpha,
                class_weight=weights,
                average=True,
                random_state=self.seed,
            )
            self.classifiers.append(classifier)

        rng = np.random.default_rng(self.seed)
        for epoch in range(epochs):
            order = rng.permutation(len(spectra))
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                self.partial_fit(spectra[indices], labels[indices])
        return self

    def partial_fit(self, spectra, labels):
        """Continue training; fit must first initialize the classifiers and weights."""
        if not self.classifiers:
            raise ValueError("Call fit before partial_fit.")
        for column, classifier in enumerate(self.classifiers):
            classifier.partial_fit(spectra, labels[:, column], classes=np.array([0, 1]))
        return self

    def predict_proba(self, spectra):
        if not self.classifiers:
            raise ValueError("Call fit before predicting.")
        return np.column_stack([
            classifier.predict_proba(spectra)[:, 1]
            for classifier in self.classifiers
        ])

    def predict(self, spectra, threshold=0.5):
        return (self.predict_proba(spectra) >= threshold).astype(int)
