"""Prepare a calibrated measurement and score all supported elements."""

from functools import lru_cache
import numpy as np
from scipy.special import expit
import torch

from app.cnn import ContrastCNN
from app.cnn_vit import CNNViT
from app.vit import SpectrumViT
from app.lines import ASSETS, catalogue
from app.preprocessing import PREPROCESSING, CNN_PREPROCESSING, prepare_spectra

CHECKPOINTS = {"vit": "vit.pt", "cnn_experimental": "cnn.pt",
               "cnn_vit": "cnn_vit.pt", "logistic": "logistic.npz"}


class LogisticClassifier:
    def __init__(self, coefficients, intercepts):
        self.coefficients = coefficients
        self.intercepts = intercepts

    def predict_proba(self, spectra):
        return expit(spectra @ self.coefficients.T + self.intercepts)


@lru_cache(maxsize=len(CHECKPOINTS))
def load_model(name):
    """Load each inference asset once per server process."""
    if name not in CHECKPOINTS:
        raise ValueError("Choose ViT, CNN, CNN + ViT or Logistic regression.")
    filename = CHECKPOINTS[name]
    if name == "logistic":
        with np.load(ASSETS / filename, allow_pickle=False) as archive:
            saved = {key: archive[key] for key in ("elements", "energy", "threshold", "preprocessing")}
            model = LogisticClassifier(archive["coefficients"], archive["intercepts"])
        expected_preprocessing = PREPROCESSING
    else:
        saved = torch.load(ASSETS / filename, map_location="cpu", weights_only=True)
        expected_preprocessing = CNN_PREPROCESSING
        if saved.get("input_channels") != 1:
            raise ValueError("The neural model checkpoint must use one input channel.")
        if name == "vit":
            if saved.get("architecture") != "vit_1d_v1":
                raise ValueError("The ViT checkpoint must use the 1D ViT architecture.")
            model = SpectrumViT(number_of_elements=len(saved["elements"]))
        elif name == "cnn_vit":
            if saved.get("architecture") != "cnn_vit_1d_v1":
                raise ValueError("Expected a CNN + ViT checkpoint.")
            model = CNNViT(number_of_elements=len(saved["elements"]))
        else:
            if saved.get("architecture", "cnn") != "cnn":
                raise ValueError("Expected a CNN checkpoint.")
            model = ContrastCNN(number_of_elements=len(saved["elements"]), input_channels=1)
        model.load_state_dict(saved["model_state"])
        model.eval()
        model.requires_grad_(False)

    if str(saved["preprocessing"]) != expected_preprocessing:
        raise ValueError("This model requires a different preprocessing pipeline.")
    return {
        "model": model,
        "elements": [str(element) for element in saved["elements"]],
        "energy": [float(value) for value in saved["energy"]],
        "threshold": float(saved["threshold"]),
        "preprocessing": expected_preprocessing,
        "checkpoint": f"app/assets/{filename}",
    }


def rebin_spectrum(counts, energies, target_energy):
    """Redistribute original counts by energy-bin overlap, before normalization."""
    counts = np.asarray(counts, dtype=float)
    energies = np.asarray(energies, dtype=float)
    target_energy = np.asarray(target_energy, dtype=float)

    if any(values.ndim != 1 or not np.isfinite(values).all()
           for values in [counts, energies, target_energy]):
        raise ValueError("Counts and energy grids must be finite one-dimensional arrays.")
    if np.any(counts < 0):
        raise ValueError("Model input requires original nonnegative measured counts.")

    if len(counts) != len(energies) or len(energies) < 2:
        raise ValueError("Counts and energies must have matching lengths.")

    if len(target_energy) < 2:
        raise ValueError("The target grid needs at least two points.")

    source_step = energies[1] - energies[0]
    target_step = target_energy[1] - target_energy[0]

    if source_step <= 0 or not np.allclose(np.diff(energies), source_step):
        raise ValueError("The measured energy grid must be uniform and increasing.")

    if target_step <= 0 or not np.allclose(np.diff(target_energy), target_step):
        raise ValueError("The target energy grid must be uniform and increasing.")

    # Boundaries of the measured and target energy bins.
    source_edges = np.r_[
        energies - source_step / 2,
        energies[-1] + source_step / 2,
    ]
    target_edges = np.r_[
        target_energy - target_step / 2,
        target_energy[-1] + target_step / 2,
    ]

    if (
        target_edges[0] < source_edges[0] - 1e-9
        or target_edges[-1] > source_edges[-1] + 1e-9
    ):
        raise ValueError("The measurement does not cover the model energy range.")

    cumulative_counts = np.r_[0, np.cumsum(counts)]
    target_cumulative = np.interp(
        target_edges, source_edges, cumulative_counts
    )

    return np.diff(target_cumulative)

def prepare_spectrum(counts, energies, target_energy, preprocessing):
    """Apply training-matched SNIP, signed log1p and normalization."""
    if preprocessing not in (PREPROCESSING, CNN_PREPROCESSING):
        raise ValueError("Unsupported preprocessing.")
    if len(target_energy) != 1501 or not np.allclose(target_energy, np.linspace(1., 16., 1501)):
        raise ValueError("SNIP checkpoints require the saved 1-16 keV grid.")
    spectrum = rebin_spectrum(counts, energies, target_energy)
    prepared = prepare_spectra([spectrum])
    return prepared[:, None, :] if preprocessing == CNN_PREPROCESSING else prepared


def identify_elements(counts, energies, model_name):
    """Return all element scores, independently of the display threshold."""
    loaded = load_model(model_name)

    prepared = prepare_spectrum(
        counts,
        energies,
        loaded["energy"],loaded["preprocessing"],
    )

    scores = loaded["model"].predict_proba(prepared)[0]
    if len(scores) != len(loaded["elements"]) or not np.isfinite(scores).all():
        raise ValueError("The model returned invalid element scores.")

    results = [
        {"element": element, "score": float(score)}
        for element, score in zip(loaded["elements"], scores)
    ]
    results.sort(key=lambda item: item["score"], reverse=True)

    return {
        "model": model_name,
        "threshold": loaded["threshold"],
        "results": results,
        "model_range_keV": [loaded["energy"][0], loaded["energy"][-1]],
        "reference_lines": reference_lines(loaded["elements"]),
        "preprocessing":loaded["preprocessing"],
        "checkpoint": loaded["checkpoint"],
    }


def reference_lines(elements):
    """Expected K/L positions only: these are not matched peaks or evidence."""
    names = {"Kalpha1": "Kα", "Kbeta1": "Kβ", "Lalpha1": "Lα", "Lbeta1": "Lβ"}
    return [
        {"element": line["element"], "line": names[line["display_name"]],
         "energy_keV": float(line["energy_keV"])}
        for line in catalogue()
        if line["element"] in elements and line["display_name"] in names
        and line["production_data_available"] and 1 <= line["energy_keV"] <= 16
    ]
