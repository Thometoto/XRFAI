import numpy as np
from pybaselines import Baseline


PREPROCESSING = "snip_0.25keV_signed_log1p_maxabs_v1"
CNN_PREPROCESSING = "snip_signedlog_noisecontrast_v1"  # The deployed model uses its first channel only.


def prepare_spectra(counts):
    energy = np.linspace(1.0, 16.0, 1501)
    fitter = Baseline(x_data=energy)
    prepared = []

    for spectrum in counts:
        spectrum = np.asarray(spectrum, dtype=float)

        if spectrum.shape != energy.shape:
            raise ValueError("Expected 1501 energy bins.")

        if not np.isfinite(spectrum).all() or np.any(spectrum < 0):
            raise ValueError("Counts must be finite and nonnegative.")

        # Same SNIP parameters and transform as during training.
        transformed = np.log1p(
            np.log1p(np.sqrt(spectrum + 1))
        )

        fitted, _ = fitter.snip(
            transformed,
            max_half_window=25,
            decreasing=True,
            smooth_half_window=3,
            filter_order=2,
        )

        background = np.expm1(np.expm1(fitted)) ** 2 - 1
        background = np.maximum(background, 0)
        corrected = spectrum - background

        transformed = (
            np.sign(corrected) * np.log1p(np.abs(corrected))
        )

        maximum = max(np.abs(transformed).max(), 1e-12)
        prepared.append(transformed / maximum)

    return np.asarray(prepared, dtype=np.float32)
