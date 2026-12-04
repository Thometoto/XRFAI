# XRFAI

XRFAI helps identify elements in X-ray fluorescence (XRF) spectra acquired with a molybdenum tube in air. It combines multi-label classification, peak and shoulder detection, physical spectral fitting and review of comparable measurement campaigns. The classifiers cover 87 elements between 1 and 16 keV.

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
5. Export the analysis as a ZIP containing `spectrum.png`, `parameters.txt` and `spectrum_analysis.txt`. The parameters include the exposure time when the raw spectrum starts with a numeric header such as `# 1800.0` (seconds). The PNG stores the complete editable analysis in compressed metadata, without changing the plot. Use **Open spectrum** with the ZIP or its original PNG to resume the analysis. Earlier ZIPs with `analysis.json` are still supported. Avoid editing or converting the PNG if the analysis will be reopened, as other software may remove its metadata.

### Measurement campaign

Select **Measurement campaign** to import a folder or several spectra. Use one campaign for a series of comparable samples, and start a new campaign for a different sample family. Select a measurement to view, calibrate or review it. **Analyze all** processes the pending measurements and then runs the collective check automatically.

The collective check uses a trained logistic supervisor with the selected neural classifier (ViT, CNN or CNN–ViT). It uses the model scores, physical evidence and the other analyzed spectra in the campaign to suggest possible omissions and false positives. These suggestions do not change predictions or the user's decisions. Select a heatmap cell for details or to inspect the spectrum. Logistic regression remains available for independent analysis but has no trained collective supervisor.

**Export campaign** downloads a ZIP with the campaign summary and reopenable per-spectrum analysis archives. Open that ZIP using **Open files** to restore the saved analyses. The supervisor was trained on synthetic campaigns of two to eight spectra. See [campaign evaluation](docs/model_evaluation.md#campaign-supervision) for the results and limitations.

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
| `app/assets/` | Trained classifiers, campaign supervisors and K/L line catalogue |
| `training/` | Spectrum generation, training and model comparison |
| `notebooks/` | ViT, CNN–ViT and final campaign experiments |
| `examples/` | Synthetic example spectrum |
| `docs/` | Evaluation results and research figures |
| `tests/` | Application, export and campaign checks |

The supplied weights allow analysis without training. See [training instructions](training/README.md) to generate spectra and train the models.

## Limitations

XRFAI provides qualitative element proposals, not concentrations or calibrated probabilities of presence. The seven experimental steel reference samples informed development and are not an independent validation dataset. Further experimental validation is needed, particularly for weak signals and overlapping emission lines.
