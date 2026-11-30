# XRFAI — Model evaluation

## Final synthetic comparison

The four deployed classifiers were evaluated on the same development benchmark of 1,500 simulated mixtures (seed 25731). The spectra were generated from validation background templates, not independent new background sources. All four models use SNIP, signed log1p and max-absolute normalization on the 1–16 keV grid (1,501 bins). Each checkpoint retains its validation-selected threshold.

| Metric | Logistic regression | CNN | 1D ViT | CNN + ViT |
|---|---:|---:|---:|---:|
| Parameters | 130,674 | 785,247 | 461,511 | 441,975 |
| Threshold | 0.90 | 0.80 | 0.90 | 0.80 |
| Full micro F1 | 0.692706 | 0.870417 | 0.877464 | 0.875778 |
| Full macro F1 | 0.674861 | 0.858672 | 0.866816 | 0.865228 |
| Detectable micro F1 | 0.709137 | 0.890221 | 0.897378 | 0.895558 |
| Detectable precision | 0.796742 | 0.955687 | 0.954197 | 0.959042 |
| Detectable recall | 0.638889 | 0.833149 | 0.846946 | 0.839956 |

Full metrics include all simulated positive labels. Detectable metrics omit positive labels masked by the simulator because the modeled signal-to-noise statistic is below its threshold (SNR² < 25). This mask is simulation-dependent; it is not an experimental ground truth.

ViT training: 10,000 training examples per refresh, 3,000 fixed validation examples, 36 training and 28 validation background templates, seed 7829, learning rate 0.001, 40 epochs, refresh interval 5, AdamW, four CPU threads. The selected checkpoint was epoch 35; training took 20.4 minutes. The CNN has a different training history, so the final comparison is not a controlled equal-training-budget architecture ablation.

The hybrid used the same training and validation sizes, seed, refresh interval, optimizer, learning rate and maximum epoch count as the ViT, with random initialization. Early stopping ended training at epoch 33. The selected checkpoint was epoch 21; training took 17.4 minutes. Both models were compared on the reused synthetic development benchmark.

The reported benchmark and figure summaries are available in `docs/figures/`. Original experimental measurements and training runs remain local. The figure scripts accept explicit paths to the necessary input data and run records. Use `--help` for the options; the published summary files do not require these private inputs to be read.

## Development calibrants

Seven measured steel calibrants were tested with automatic Ar/Mo calibration and the same preprocessing as the application. Reference sets contain the elements listed on the photographed labels plus Fe, excluding C because it is outside the model's classes. All seven raw files matched the hashes in the archived composition-reference annotations.

| Sample | Logistic hits / 12 | CNN hits / 12 | ViT hits / 12 | Hybrid hits / 12 | Logistic unlisted | CNN unlisted | ViT unlisted | Hybrid unlisted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SS431 | 2 | 3 | 6 | 6 | 0 | 3 | 4 | 3 |
| SS432 | 1 | 5 | 7 | 6 | 0 | 4 | 2 | 2 |
| SS433 | 2 | 5 | 7 | 6 | 0 | 4 | 4 | 4 |
| SS434 | 2 | 4 | 7 | 6 | 0 | 4 | 5 | 1 |
| SS435 | 1 | 4 | 7 | 7 | 2 | 2 | 2 | 3 |
| SS451 | 1 | 7 | 8 | 6 | 0 | 3 | 3 | 1 |
| SS452 | 1 | 5 | 8 | 7 | 0 | 3 | 2 | 2 |
| **Total / 84 listed instances** | **10** | **33** | **50** | **44** | **2** | **23** | **22** | **16** |

These are counts of reference-listed element proposals, not experimental F1 or validated detection recall. Some listed elements may be below the detection limit; unlisted elements are not established negatives (complete composition certificates are unavailable). The calibrants informed simulator development, so they are not independent validation specimens. The result supports selecting the ViT for this application version, not a claim of 90% identification accuracy on real samples.

## Deployment

ViT is the default classifier; CNN, CNN + ViT, and logistic regression remain selectable. Physical peak/shoulder detection, candidate-line and artifact fitting, user review, and export stay separate from the learned scores. Model outputs are not calibrated probabilities. Identification of real samples still requires interpretation, particularly for overlapping lines and weak signals.

## Campaign supervision

The final experiment used 200 synthetic campaigns of 2–8 spectra. The training, validation and test partitions contained 120, 40 and 40 campaigns, respectively (594, 204 and 200 spectra). Entire campaigns and their background partitions were kept separate. Five additional material families were included in the test partition. Each neural classifier was kept fixed. The supervisor uses the classifier score, physical evidence and the corresponding evidence from the other spectra in the campaign.

The following results use detectable simulation labels on the reserved test campaigns. The local model uses only the current spectrum; the collective model also uses the other spectra. Review thresholds were selected on the synthetic validation partition, not the test partition. The F1 gains below are from an **experimental offline add/remove policy**, not automatic corrections performed by the application.

| Classifier | Original F1 | Local F1 | Collective F1 | Original FP / FN | Collective FP / FN |
|---|---:|---:|---:|---:|---:|
| ViT | 0.894 | 0.903 | 0.943 | 39 / 96 | 7 / 65 |
| CNN | 0.888 | 0.900 | 0.925 | 14 / 123 | 26 / 70 |
| CNN–ViT | 0.903 | 0.912 | 0.925 | 20 / 101 | 17 / 78 |

On the seven measured development calibrants, the experimental policy increased agreement with listed elements for the CNN and CNN–ViT (apparent micro F1 0.471 to 0.549 and 0.611 to 0.658). ViT agreement was essentially unchanged (0.641 to 0.640). These figures assume unlisted elements are absent, which the incomplete reference lists cannot establish. The two calibrant families were evaluated separately. This is not independent real-spectrum detection accuracy.

The application therefore uses the collective model only to suggest reviews in comparable campaigns. A genuine rare element can still be missed or wrongly flagged. Manual decisions are shown separately from learned scores, and no element is automatically added or removed. Further validation on independent measured campaigns is required. The final training notebook and dataset generator are linked in the [training instructions](../training/README.md#campaign-supervision-experimental).
