# XRFAI

XRFAI helps identify elements in X-ray fluorescence (XRF) spectra acquired with a molybdenum tube in air. It combines multi-label classification, peak and shoulder detection, and physical spectral fitting. The classifiers cover 87 elements between 1 and 16 keV.

![Analysis workflow](docs/figures/architecture_xrfai.png)

## Installation

Use Python 3.12. From the project folder, run these commands in Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.webapp
```

After installation, you can also open `Launch-XRFAI.bat`. The local application opens at <http://127.0.0.1:8000/>. Press Ctrl+C in the terminal to stop it.

## Analysis

1. Import a text file containing one nonnegative integer count per channel. Try the [synthetic Fe spectrum](examples/fe.txt).
2. Calibrate the energy using Ar and Mo, or select two reference peaks manually.
3. Select a classifier and analyse the spectrum. The models use the same 1–16 keV grid and SNIP-based preprocessing.
4. Review peaks, shoulders and proposed elements or artefacts. The physical fit uses the original counts separately from the classifier scores.
5. Export the analysis as a text report with a spectrum image, or save the review as JSON.

## Models

| Model | Threshold | Synthetic micro F1 |
|---|---:|---:|
| Logistic regression | 0.90 | 0.693 |
| CNN | 0.80 | 0.870 |
| ViT | 0.90 | 0.877 |
| CNN–ViT | 0.80 | 0.876 |

The scores are from a common development benchmark of 1,500 simulated spectra. They are not measures of accuracy on experimental samples. ViT is the default classifier. See [model evaluation](docs/model_evaluation.md) for the results and limitations.

## Project layout

| Folder | Contents |
|---|---|
| `app/` | Web interface, preprocessing, classifiers and physical analysis |
| `app/assets/` | Trained models and K/L line catalogue |
| `training/` | Spectrum generation, training and model comparison |
| `notebooks/` | ViT and CNN–ViT experiments |
| `examples/` | Synthetic example spectrum |
| `docs/` | Evaluation results and research figures |
| `tests/` | Application and export checks |

The supplied weights allow analysis without training. See [training instructions](training/README.md) to generate spectra and train the models.

## Tests

```powershell
python -B tests/check_app.py
python -B tests/check_analysis_export.py
```

## Limitations

XRFAI provides qualitative element proposals, not concentrations or calibrated probabilities of presence. The seven experimental steel reference samples informed development and are not an independent validation dataset. Further experimental validation is needed, particularly for weak signals and overlapping emission lines.
