"""Train the logistic baseline on two separate synthetic splits."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from app.preprocessing import PREPROCESSING, prepare_spectra
from training.logistic_model import LogisticModel


def load_split(path):
    with np.load(path, allow_pickle=False) as dataset:
        return dataset['counts'], dataset['labels'], dataset['elements'], dataset['energy']


def save_model(path, model, elements, energy, threshold):
    coefficients = np.stack([classifier.coef_[0] for classifier in model.classifiers])
    intercepts = np.asarray([classifier.intercept_[0] for classifier in model.classifiers])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez_compressed(stream, coefficients=coefficients, intercepts=intercepts,
                            elements=np.asarray(elements, dtype=str), energy=energy,
                            threshold=threshold, preprocessing=PREPROCESSING)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True, help='Directory with train.npz and validation.npz')
    parser.add_argument('--output', type=Path, required=True, help='New checkpoint in training/local')
    parser.add_argument('--epochs', type=int, default=120)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    train, labels, elements, energy = load_split(args.dataset / 'train.npz')
    valid, expected, valid_elements, valid_energy = load_split(args.dataset / 'validation.npz')
    if not np.array_equal(elements, valid_elements) or not np.array_equal(energy, valid_energy):
        raise ValueError('Training and validation must use the same elements and energy grid.')
    if not np.array_equal(energy, np.linspace(1., 16., 1501)):
        raise ValueError('Training requires the app energy grid.')
    model = LogisticModel().fit(prepare_spectra(train), labels, epochs=args.epochs)
    threshold = .9
    scores = model.predict_proba(prepare_spectra(valid))
    print(f'Validation F1 micro: {f1_score(expected, scores >= threshold, average="micro", zero_division=0):.3f}')
    save_model(args.output, model, elements, energy, threshold)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
