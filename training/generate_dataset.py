"""Save fixed synthetic splits for logistic regression."""

import argparse
from pathlib import Path

import numpy as np

from training.simulator import RealisticGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backgrounds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-size", type=int, default=6556)
    parser.add_argument("--validation-size", type=int, default=1356)
    parser.add_argument("--seed", type=int, default=7829)
    args = parser.parse_args()
    if min(args.train_size, args.validation_size) < 1:
        parser.error("Split sizes must be positive.")
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.backgrounds, allow_pickle=False) as backgrounds:
        for split, size, seed in (("train", args.train_size, args.seed),
                                  ("validation", args.validation_size, args.seed + 1)):
            generator = RealisticGenerator(backgrounds[split], seed)
            if not np.array_equal(backgrounds["energy"], generator.energy):
                raise ValueError("Backgrounds must use the model energy grid.")
            counts, labels, mask = generator.dataset(size)
            np.savez_compressed(args.output / f"{split}.npz", counts=counts,
                                labels=labels, mask=mask, elements=generator.elements,
                                energy=generator.energy)
            print(f"{split}: {counts.shape[0]} spectra")


if __name__ == "__main__":
    main()
