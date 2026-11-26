"""Build SNIP continuum templates from separately grouped raw measurements."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from pybaselines import Baseline

from app.calibration import calibrate_spectrum
from app.identification import rebin_spectrum
from app.spectrum import read_raw_spectrum


def read_backgrounds(folder, energy, seen):
    fitter = Baseline(x_data=energy)
    backgrounds = []
    for path in sorted(folder.rglob('*.txt')):
        try:
            counts = read_raw_spectrum(path.read_bytes())
            signature = hashlib.sha256(np.asarray(counts, dtype=np.int64).tobytes()).digest()
            if signature in seen:
                print(f'Skipped duplicate: {path}')
                continue
            calibration = calibrate_spectrum(counts)
            spectrum = rebin_spectrum(counts, calibration['energies'], energy)
        except (OSError, ValueError) as error:
            print(f'Skipped {path}: {error}')
            continue
        signal = np.log1p(np.log1p(np.sqrt(spectrum + 1)))
        fitted, _ = fitter.snip(signal, max_half_window=40, decreasing=True,
                                smooth_half_window=3, filter_order=2)
        backgrounds.append(np.maximum(np.expm1(np.expm1(fitted)) ** 2 - 1, 0))
        seen.add(signature)
    if not backgrounds:
        raise ValueError(f'No compatible Mo/Ar measurements in {folder}.')
    return np.asarray(backgrounds, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    energy = np.linspace(1., 16., 1501)
    seen = set()
    train = read_backgrounds(args.train, energy, seen)
    validation = read_backgrounds(args.validation, energy, seen)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, train=train, validation=validation, energy=energy)
    print(f'Saved {len(train)} training and {len(validation)} validation backgrounds to {args.output}')


if __name__ == '__main__':
    main()
