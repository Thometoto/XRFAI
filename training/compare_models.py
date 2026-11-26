"""Compare classifiers on the same simulated spectra."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from app.cnn import ContrastCNN
from app.cnn_vit import CNNViT
from app.identification import LogisticClassifier
from app.preprocessing import PREPROCESSING
from app.preprocessing import CNN_PREPROCESSING
from training.simulator import RealisticGenerator
from training.train_cnn import measure, predict_scores, prepare_dataset
from app.vit import SpectrumViT


def evaluate(path, architecture, spectra, labels, mask, generator):
    if architecture == "logistic":
        with np.load(path, allow_pickle=False) as saved:
            if (saved["elements"].tolist() != generator.elements or
                    not np.array_equal(saved["energy"], generator.energy) or
                    str(saved["preprocessing"]) != PREPROCESSING):
                raise ValueError(f"Incompatible logistic checkpoint: {path}")
            model = LogisticClassifier(saved["coefficients"], saved["intercepts"])
            scores = model.predict_proba(spectra[:, 0, :])
            return {"checkpoint": str(path),
                    "parameters": model.coefficients.size + model.intercepts.size,
                    **measure(labels, scores, mask, float(saved["threshold"]))}

    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["elements"] != generator.elements or
            not np.array_equal(saved["energy"], generator.energy) or
            saved["preprocessing"] != CNN_PREPROCESSING or saved["input_channels"] != 1):
        raise ValueError(f"Incompatible classes, grid or preprocessing in {path}.")
    if architecture == "vit":
        if saved.get("architecture") != "vit_1d_v1":
            raise ValueError(f"Expected a 1D ViT checkpoint in {path}.")
        model = SpectrumViT(len(saved["elements"]))
    elif architecture == "cnn_vit":
        if saved.get("architecture") != "cnn_vit_1d_v1":
            raise ValueError(f"Expected a CNN–ViT checkpoint in {path}.")
        model = CNNViT(len(saved["elements"]))
    else:
        if saved.get("architecture", "cnn") != "cnn":
            raise ValueError(f"Expected a CNN checkpoint in {path}.")
        model = ContrastCNN(len(saved["elements"]), input_channels=1)
    model.load_state_dict(saved["model_state"])
    scores = predict_scores(model, spectra, torch.device("cpu"))
    return {
        "checkpoint": str(path),
        "parameters": sum(value.numel() for value in model.parameters()),
        **measure(labels, scores, mask, float(saved["threshold"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backgrounds", type=Path, required=True)
    parser.add_argument("--vit", type=Path, default=Path("app/assets/vit.pt"))
    parser.add_argument("--hybrid", type=Path, default=Path("app/assets/cnn_vit.pt"))
    parser.add_argument("--logistic", type=Path, default=Path("app/assets/logistic.npz"))
    parser.add_argument("--cnn", type=Path, action="append", help="May be supplied more than once.")
    parser.add_argument("--seed", type=int, required=True, help="A new simulation seed, separate from validation.")
    parser.add_argument("--size", type=int, default=1500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be positive.")
    torch.set_num_threads(4)
    with np.load(args.backgrounds, allow_pickle=False) as backgrounds:
        if not np.array_equal(backgrounds["energy"], np.linspace(1., 16., 1501)):
            raise ValueError("Backgrounds must use the 1–16 keV grid.")
        simulator = RealisticGenerator(backgrounds["validation"], args.seed)
    spectra, labels, mask = prepare_dataset(simulator, args.size)
    paths = [(path, "cnn") for path in (args.cnn or [Path("app/assets/cnn.pt")])]
    paths += [(args.vit, "vit"), (args.hybrid, "cnn_vit"), (args.logistic, "logistic")]
    report = {
        "seed": args.seed,
        "spectra": args.size,
        "backgrounds": "validation templates, new simulated mixtures and noise",
        "models": [dict(model=architecture, **evaluate(path, architecture, spectra, labels, mask, simulator))
                   for path, architecture in paths],
    }
    print(json.dumps(report, indent=2))
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(report, output, indent=2)


if __name__ == "__main__":
    main()
