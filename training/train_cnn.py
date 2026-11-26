"""Train a neural classifier on refreshed synthetic spectra."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.nn.functional import binary_cross_entropy_with_logits

from app.cnn import ContrastCNN
from app.cnn_vit import CNNViT
from app.vit import SpectrumViT
from app.preprocessing import CNN_PREPROCESSING, prepare_spectra
from training.simulator import RealisticGenerator


MODELS = {
    "cnn": (ContrastCNN, "cnn"),
    "vit": (SpectrumViT, "vit_1d_v1"),
    "cnn_vit": (CNNViT, "cnn_vit_1d_v1"),
}


def prepare_dataset(simulator, size):
    counts, labels, mask = simulator.dataset(size)
    return prepare_spectra(counts)[:, None, :], labels, mask


def measure(labels, scores, mask, threshold):
    predicted = scores >= threshold
    known = mask.astype(bool)
    return {
        'threshold': threshold,
        'f1_micro': f1_score(labels, predicted, average='micro', zero_division=0),
        'f1_macro': f1_score(labels, predicted, average='macro', zero_division=0),
        'detectable_f1': f1_score(labels[known], predicted[known], zero_division=0),
        'detectable_precision': precision_score(labels[known], predicted[known], zero_division=0),
        'detectable_recall': recall_score(labels[known], predicted[known], zero_division=0),
    }


def predict_scores(model, spectra, device):
    model.eval()
    with torch.inference_mode():
        inputs = torch.from_numpy(spectra)
        return np.concatenate([model(batch.to(device)).sigmoid().cpu().numpy()
                               for batch in inputs.split(64)])


def main(argv=None, *, model_type='cnn'):
    parser = argparse.ArgumentParser(description=f'Train the {model_type.upper()} on refreshed XRF simulations.')
    parser.add_argument('--backgrounds', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New run directory in training/local')
    if model_type == 'cnn':
        parser.add_argument('--init-from', type=Path, help='Optional existing one-channel CNN weights')
    else:
        parser.set_defaults(init_from=None)
    parser.add_argument('--train-size', type=int, default=10000)
    parser.add_argument('--validation-size', type=int, default=3000)
    parser.add_argument('--epochs', type=int, default=80 if model_type == "cnn" else 40)
    parser.add_argument('--refresh-every', type=int, default=5)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=6200 if model_type == "cnn" else 7829)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    if min(args.train_size, args.validation_size, args.epochs, args.refresh_every, args.threads) < 1:
        parser.error('Dataset sizes, epochs, refresh interval and thread count must be positive.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available in this Python environment.')
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.backgrounds, allow_pickle=False) as backgrounds:
        if not np.array_equal(backgrounds['energy'], np.linspace(1., 16., 1501)):
            raise ValueError('Backgrounds must use the 1–16 keV grid.')
        train = RealisticGenerator(backgrounds['train'], args.seed)
        validation = RealisticGenerator(backgrounds['validation'], args.seed + 1)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                          'cpu' if args.device == 'auto' else args.device)
    rng = np.random.default_rng(args.seed + 10)
    model_class, architecture = MODELS[model_type]
    model = model_class(len(train.elements)) if model_type != "cnn" else model_class(len(train.elements), input_channels=1)
    if args.init_from:
        initial = torch.load(args.init_from, map_location='cpu', weights_only=True)
        if initial['elements'] != train.elements or initial['input_channels'] != 1:
            raise ValueError('Initial weights must use the same element order and one channel.')
        model.load_state_dict(initial['model_state'])

    model.to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f'{model_type.upper()}: {parameter_count:,} parameters on {device}', flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=.5)
    X_valid, y_valid, mask_valid = prepare_dataset(validation, args.validation_size)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / 'best.pt'
    history = []
    best_f1 = -1.
    best_epoch = 0
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        if (epoch - 1) % args.refresh_every == 0:
            X, labels, mask = prepare_dataset(train, args.train_size)
            inputs, targets, known = map(torch.from_numpy, (X, labels, mask))
            if epoch == 1:
                positives = (labels * mask).sum(axis=0)
                if np.any(positives == 0):
                    raise ValueError('Increase --train-size to cover every element.')
                negatives = ((1 - labels) * mask).sum(axis=0)
                weights = torch.from_numpy(np.sqrt(negatives / positives).clip(1, 10)).to(device)

        model.train()
        order = rng.permutation(len(inputs))
        for start in range(0, len(order), 64):
            batch = order[start:start + 64]
            x_batch = inputs[batch].to(device)
            y_batch = targets[batch].to(device)
            mask_batch = known[batch].to(device)
            optimizer.zero_grad()
            losses = binary_cross_entropy_with_logits(model(x_batch), y_batch,
                                                      pos_weight=weights, reduction='none')
            loss = (losses * mask_batch).sum() / mask_batch.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()

        metrics = measure(y_valid, predict_scores(model, X_valid, device), mask_valid, .5)
        history.append({'epoch': epoch, **metrics})
        macro = metrics['f1_macro']
        scheduler.step(macro)
        if macro > best_f1:
            best_f1, best_epoch = macro, epoch
            torch.save({'model_state': model.state_dict(), 'elements': train.elements,
                        'energy': train.energy.tolist(), 'input_channels': 1,
                        'preprocessing': CNN_PREPROCESSING, 'threshold': .5,
                        'architecture': architecture}, output)
        print(f'Epoch {epoch}: validation macro F1={macro:.3f}, best epoch={best_epoch}', flush=True)
        if epoch >= 20 and epoch - best_epoch >= 12:
            break

    saved = torch.load(output, map_location='cpu', weights_only=True)
    model.load_state_dict(saved['model_state'])
    scores = predict_scores(model, X_valid, device)
    grid = [measure(y_valid, scores, mask_valid, step / 10) for step in range(2, 10)]
    eligible = [row for row in grid if min(row['detectable_precision'], row['detectable_recall']) >= .9]
    final = max(eligible or grid, key=lambda row: row['detectable_f1'])
    saved['threshold'] = final['threshold']
    torch.save(saved, output)
    report = {'model': model_type, 'parameters': parameter_count, 'device': str(device),
              'seconds': perf_counter() - started, 'best_epoch': best_epoch,
              'selected': final, 'thresholds': grid, 'history': history,
              'masked_positive_fraction': float(((y_valid == 1) & (mask_valid == 0)).sum() / max(y_valid.sum(), 1)),
              'settings': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}}
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved {output}; selected threshold: {saved["threshold"]:.2f}')


if __name__ == '__main__':
    main()
