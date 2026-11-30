"""Generate diverse synthetic campaign features for all three neural classifiers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from app.campaign import PHYSICAL_STATES, physical_states
from training.simulator import RealisticGenerator


MODEL_NAMES = ["vit", "cnn_experimental", "cnn_vit"]
ENERGY = np.linspace(1.0, 16.0, 1501).tolist()
BACKGROUND_SPLIT_SEED = 61317
TRAIN_FAMILIES = [
    ("Steel", "Fe", ["Cr", "Ni"], ["Cu", "Mn", "Mo"]),
    ("Fe-rich", "Fe", ["Cr", "Mn"], ["Ni", "Cu", "Ti"]),
    ("Copper alloy", "Cu", ["Zn", "Sn"], ["Fe", "Ni", "Pb"]),
    ("Aluminium alloy", "Al", ["Si", "Ti"], ["Mn", "Cu", "Zn"]),
    ("Mineral", "Ca", ["Ti", "Fe"], ["K", "Sr", "Mn"]),
    ("Titanium alloy", "Ti", ["Al", "V"], ["Fe", "Cr", "Mn"]),
    ("Zinc alloy", "Zn", ["Al", "Cu"], ["Sn", "Fe", "Ni"]),
    ("Silicate", "Si", ["Al", "K"], ["Ca", "Ti", "Fe"]),
    ("Tin alloy", "Sn", ["Cu", "Pb"], ["Zn", "Fe", "Ni"]),
    ("Mn-rich", "Mn", ["Fe", "Cr"], ["Ni", "Cu", "Ti"]),
]
NEW_FAMILIES = [
    ("Nickel alloy", "Ni", ["Cr", "Fe"], ["Cu", "Mo", "Mn", "Ti"]),
    ("Mg-rich", "Mg", ["Al", "Si"], ["Ca", "Mn", "Zn"]),
    ("Sr-bearing mineral", "Sr", ["Ca", "Fe"], ["Ti", "Zn", "Ba"]),
    ("Mo alloy", "Mo", ["Fe", "Cr"], ["Ni", "Cu", "W"]),
    ("Ba-bearing mineral", "Ba", ["Ca", "Ti"], ["Sr", "Fe", "Mn"]),
]


def split_backgrounds(count):
    """Reproduce the original disjoint campaign background partitions."""
    if count < 3:
        raise ValueError("At least three validation background templates are required.")
    return np.array_split(np.random.default_rng(BACKGROUND_SPLIT_SEED).permutation(count), 3)


def analyze_one(task):
    counts, elements = task
    from app.peaks import analyze_peaks

    with threadpool_limits(limits=1):
        result = analyze_peaks(counts.tolist(), ENERGY)
    states = physical_states(result["peaks"], elements)
    return [PHYSICAL_STATES.index(states[element]) for element in elements]


def physical_features(counts, elements, workers):
    """Summarize physical evidence with the same function as the application."""
    tasks = [(spectrum, elements) for spectrum in counts]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, states in enumerate(pool.map(analyze_one, tasks), 1):
            results.append(states)
            if i % 10 == 0 or i == len(tasks):
                print(f"Physical verification: {i}/{len(tasks)}", flush=True)
    return np.asarray(results, dtype=np.int8)


def campaign_context(scores, physical, campaigns, threshold):
    """Exclude the evaluated sample from its own campaign context."""
    votes = np.zeros_like(scores, dtype=np.int8)
    medians = np.zeros_like(scores)
    support = np.zeros_like(scores, dtype=np.int8)
    for campaign in np.unique(campaigns):
        group = np.flatnonzero(campaigns == campaign)
        for i in group:
            others = group[group != i]
            votes[i] = (scores[others] >= threshold).sum(axis=0)
            medians[i] = np.median(scores[others], axis=0)
            support[i] = (physical[others] >= PHYSICAL_STATES.index("Supported")).sum(axis=0)
    return votes, medians, support


def generate_campaigns(backgrounds, background_ids, campaigns, seed):
    """Keep entire campaigns together and vary their size and composition."""
    train_count = campaigns * 3 // 5
    validation_count = campaigns // 5
    halves = campaigns // 10
    partitions = [
        ("train", TRAIN_FAMILIES, train_count // len(TRAIN_FAMILIES), 0),
        ("validation", TRAIN_FAMILIES, validation_count // len(TRAIN_FAMILIES), 1),
        ("test", TRAIN_FAMILIES, halves // len(TRAIN_FAMILIES), 2),
        ("test", NEW_FAMILIES, halves // len(NEW_FAMILIES), 2),
    ]
    rows = []
    campaign_number = 0
    for part, (split, families, repeats, background_group) in enumerate(partitions):
        generator = RealisticGenerator(backgrounds[background_ids[background_group]], seed + 100 + part)
        rng = np.random.default_rng(seed + 1 + part)
        elements = generator.elements
        start = len(rows)
        for family, matrix, minors, extras in families:
            pool = list(dict.fromkeys(minors + extras))
            for _ in range(repeats):
                campaign_number += 1
                size = int(rng.integers(2, 9))
                main = 10 ** rng.uniform(5.0, 7.0)
                selected = [str(e) for e in rng.choice(pool, size=rng.integers(2, 4), replace=False)]
                common = {matrix: main}
                common.update({e: main * 10 ** rng.uniform(-3.0, -1.1) for e in selected})
                weak, absent = [str(e) for e in rng.choice(selected, size=2, replace=False)]
                rare = str(rng.choice([e for e in pool if e not in selected]))
                weak_i, absent_i = rng.choice(size, size=2, replace=False)
                rare_i = int(rng.integers(size))
                weak_factor = 10 ** rng.uniform(-2.5, -0.6)
                rare_area = main * 10 ** rng.uniform(-3.2, -1.4)
                for i in range(size):
                    areas = {e: area * rng.uniform(0.5, 1.5) for e, area in common.items()}
                    case = np.full(len(elements), "", dtype="U8")
                    if i == weak_i:
                        areas[weak] *= weak_factor
                        case[elements.index(weak)] = "weak"
                    if i == absent_i:
                        del areas[absent]
                        case[elements.index(absent)] = "absent"
                    if i == rare_i:
                        areas[rare] = rare_area
                        case[elements.index(rare)] = "rare"
                    counts, labels, mask, _ = generator.generate(list(areas.items()))
                    rows.append((campaign_number, split, family, case,
                                 np.rint(counts).astype(np.int64), labels, mask))
        print(f"{split}: {len(families) * repeats} campaigns, {len(rows) - start} spectra", flush=True)
    return elements, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backgrounds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--campaigns", type=int, default=200)
    parser.add_argument("--seed", type=int, default=82317)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.campaigns < 100 or args.campaigns % 100 or args.workers < 1:
        parser.error("Use a campaign count divisible by 100 and at least one worker.")
    if args.output.exists():
        raise FileExistsError(args.output)

    background_hash = sha256(args.backgrounds.read_bytes()).hexdigest()
    with np.load(args.backgrounds, allow_pickle=False) as data:
        if not np.array_equal(data["energy"], ENERGY):
            raise ValueError("Unexpected background grid.")
        background_ids = split_backgrounds(len(data["validation"]))
        elements, rows = generate_campaigns(data["validation"], background_ids, args.campaigns, args.seed)

    campaigns = np.asarray([r[0] for r in rows])
    splits = np.asarray([r[1] for r in rows])
    families = np.asarray([r[2] for r in rows])
    cases = np.stack([r[3] for r in rows])
    counts = np.stack([r[4] for r in rows])
    labels = np.stack([r[5] for r in rows]).astype(bool)
    known = np.stack([r[6] for r in rows]).astype(bool)
    group_sizes = np.bincount(campaigns)
    peers = group_sizes[campaigns] - 1

    import torch
    from app.identification import load_model, prepare_spectrum
    from app.lines import ASSETS

    torch.set_num_threads(4)
    loaded = [load_model(name) for name in MODEL_NAMES]
    for model in loaded:
        if model["elements"] != elements or model["energy"] != loaded[0]["energy"] or model["preprocessing"] != loaded[0]["preprocessing"]:
            raise ValueError("The three models must share the class order, grid and preprocessing.")
    prepared = np.concatenate([prepare_spectrum(spectrum, ENERGY, loaded[0]["energy"], loaded[0]["preprocessing"]) for spectrum in counts])
    scores = np.stack([model["model"].predict_proba(prepared, batch_size=64) for model in loaded])
    thresholds = np.array([model["threshold"] for model in loaded])
    print(f"Classified {scores.shape[1]} spectra with {len(MODEL_NAMES)} models", flush=True)

    physical = physical_features(counts, elements, args.workers)
    votes, medians = [], []
    for score, threshold in zip(scores, thresholds):
        v, m, support = campaign_context(score, physical, campaigns, threshold)
        votes.append(v)
        medians.append(m)
    hashes = [sha256((ASSETS / Path(model["checkpoint"]).name).read_bytes()).hexdigest() for model in loaded]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        np.savez_compressed(file, models=MODEL_NAMES, elements=elements, campaigns=campaigns,
                            splits=splits, families=families, cases=cases, labels=labels, known=known,
                            scores=scores, thresholds=thresholds, physical=physical, physical_states=PHYSICAL_STATES,
                            other_votes=np.stack(votes), other_median=np.stack(medians), other_physical=support,
                            peers=peers, seed=args.seed, model_hashes=hashes, background_hash=background_hash,
                            train_background_ids=background_ids[0], validation_background_ids=background_ids[1],
                            test_background_ids=background_ids[2])
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
