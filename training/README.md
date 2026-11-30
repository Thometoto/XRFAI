# Training

Run the commands from the project root using the installed Python environment.

```powershell
python -m pip install -r training/requirements.txt
```

## Background templates

Split your raw Mo/air measurements by specimen or acquisition series. Store the training and validation spectra in separate folders. Keep independent specimens for final evaluation.

```powershell
python -m training.build_backgrounds --train training/local/train_measurements --validation training/local/validation_measurements --output training/local/backgrounds.npz
```

This file is required by the simulator. The original measurements and background library are not distributed in the repository. Generated spectra are simulations of detected counts, not concentrations.

## Neural classifiers

The CNN, ViT and CNN–ViT share the same generator, SNIP preprocessing and training loop. Training spectra are refreshed every five epochs by default. Each run writes `best.pt` and `report.json` into a new directory.

```powershell
python -m training.train_cnn --backgrounds training/local/backgrounds.npz --output training/local/cnn_run --seed 7829 --epochs 40 --device auto
python -m training.train_vit --backgrounds training/local/backgrounds.npz --output training/local/vit_run --device auto
python -m training.train_cnn_vit --backgrounds training/local/backgrounds.npz --output training/local/hybrid_run --device auto
```

The ViT and hybrid defaults follow the experiment: 10,000 training spectra per refresh, 3,000 fixed validation spectra, 40 epochs, learning rate 0.001 and seed 7829. The CNN also accepts `--init-from` to load compatible pretrained weights. The supplied final CNN had a different training history.

For interactive experiments, install `matplotlib` and `ipykernel` and open the two notebooks after creating the background library. They use the same training code as the scripts.

## Logistic regression

Generate fixed training and validation datasets, then train the logistic baseline:

```powershell
python -m training.generate_dataset --backgrounds training/local/backgrounds.npz --output training/local/synthetic_dataset
python -m training.train_logistic --dataset training/local/synthetic_dataset --output training/local/logistic_run.npz
```

The original logistic model was trained on an earlier fixed synthetic dataset. Newly generated data will not reproduce its original weights exactly.

## Comparison

Evaluate all four supplied classifiers on the same simulated spectra:

```powershell
python -m training.compare_models --backgrounds training/local/backgrounds.npz --seed 25731 --size 1500
```

The command supports alternate checkpoints. The simulations use validation backgrounds, so this is a development benchmark, not independent real-spectrum validation. A different background library will give different scores.

Deploy a new checkpoint by replacing the corresponding asset only after evaluation. Match the class order, energy grid and preprocessing. New runs and local data remain in `training/local/`.

## Campaign supervision (experimental)

Open `notebooks/campaign_final.ipynb` to reproduce the final synthetic experiment for all three neural classifiers. It compares a local logistic supervisor with one using information from the other spectra in the same campaign. Install the notebook dependencies and build the background library first. The notebook generates or loads a local feature dataset. You can also generate it directly:

```powershell
python -m training.campaign_final_dataset --backgrounds training/local/backgrounds.npz --output training/local/campaign_final_200.npz --campaigns 200 --seed 82317 --workers 4
```

The generator splits the validation background templates into disjoint partitions using seed 61317, then generates 200 campaigns with 2–8 spectra each. The notebook trains the supervisors and chooses experimental review thresholds on synthetic validation campaigns. It saves its coefficients and evaluation report under `training/local/`. The supplied application checkpoint is not overwritten.

The trained supervisors prioritise possible omissions and false positives; they do not change the application's predictions. The measured reference spectra and the original background library are not distributed. The recorded results and their limitations are in [model evaluation](../docs/model_evaluation.md#campaign-supervision). A new background library will give different results.
