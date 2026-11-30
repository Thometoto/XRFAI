"""Review suggestions using other spectra from the same measurement group."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

ASSETS = Path(__file__).resolve().parent / "assets"
CHECKPOINTS = {"vit": "vit.pt", "cnn_experimental": "cnn.pt", "cnn_vit": "cnn_vit.pt"}
PHYSICAL_STATES = ["No match", "No support", "Review", "Supported", "Auto"]


def physical_states(peaks, elements):
    """Use the same physical evidence categories as the training notebook."""
    evidence = {element: [] for element in elements}
    supported = {"supported_family", "supported_overlap", "supported_unresolved"}
    for peak in peaks:
        for candidate in peak["candidates"]:
            element = candidate.get("element")
            if element in evidence and not candidate.get("included_in"):
                evidence[element].append((candidate["key"] in peak["automatic_choices"],
                                          candidate.get("physical_status")))
    states = {}
    for element, matches in evidence.items():
        if not matches:
            state = 0
        elif any(auto for auto, _ in matches):
            state = 4
        elif any(status in supported for _, status in matches):
            state = 3
        elif all(status == "not_supported" for _, status in matches):
            state = 1
        else:
            state = 2
        states[element] = PHYSICAL_STATES[state]
    return states


@lru_cache(maxsize=3)
def load_supervisor(model):
    if model not in CHECKPOINTS:
        raise ValueError("Collective supervision is available for ViT, CNN and CNN + ViT only.")
    with np.load(ASSETS / "campaign_supervisors.npz", allow_pickle=False) as saved:
        index = saved["models"].tolist().index(model)
        fingerprint = sha256((ASSETS / CHECKPOINTS[model]).read_bytes()).hexdigest()
        if fingerprint != saved["model_hashes"][index]:
            raise ValueError("The campaign supervisor does not match this classifier checkpoint.")
        if saved["physical_states"].tolist() != PHYSICAL_STATES:
            raise ValueError("Incompatible campaign physical states.")
        return {"elements": saved["elements"].tolist(), "threshold": float(saved["base_thresholds"][index]),
                **{key: saved["campaign_" + key][index] for key in
                   ("mean", "scale", "coefficients", "intercepts", "policy")}}


def supervise_campaign(data):
    model = data.get("model")
    if not isinstance(model, str) or model not in CHECKPOINTS:
        raise ValueError("Collective supervision is available for ViT, CNN and CNN + ViT only.")
    config = load_supervisor(model)
    elements = config["elements"]
    threshold = config["threshold"]
    samples = data.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Provide analyzed spectra with group names.")
    groups, seen = {}, set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Invalid campaign sample.")
        sid, group = sample.get("id"), sample.get("group")
        if not isinstance(sid, str) or not sid or sid in seen or not isinstance(group, str) or not group.strip():
            raise ValueError("Each analyzed spectrum needs a unique ID and an explicit group.")
        seen.add(sid)
        scores, physics = sample.get("scores"), sample.get("physics")
        if not isinstance(scores, dict) or not isinstance(physics, dict) or set(scores) != set(elements) or set(physics) != set(elements):
            raise ValueError("Campaign inputs must cover the trained element catalogue.")
        try:
            values = np.array([scores[e] for e in elements], dtype=float)
            states = np.array([PHYSICAL_STATES.index(physics[e]) for e in elements])
        except (TypeError, ValueError):
            raise ValueError("Invalid classifier scores or physical evidence.") from None
        if values.shape != (len(elements),) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Classifier scores must be finite values between 0 and 1.")
        groups.setdefault(group.strip(), []).append((sid, values, states))

    results, notices = {}, []
    remove_limit, add_limit = config["policy"]
    for group, members in groups.items():
        for sid, _, _ in members:
            results[sid] = []
        if len(members) < 2:
            notices.append(f"{group}: at least two analyzed spectra are required.")
            continue
        if len(members) > 8:
            notices.append(f"{group}: more than eight spectra; outside the training group-size range.")
        for i, (sid, scores, states) in enumerate(members):
            others = [member for j, member in enumerate(members) if i != j]
            other_scores = np.stack([member[1] for member in others])
            other_states = np.stack([member[2] for member in others])
            vote = (other_scores >= threshold).mean(axis=0)
            median = np.median(other_scores, axis=0)
            support = (other_states >= 3).mean(axis=0)
            p = np.clip(scores, 1e-5, 1 - 1e-5)
            features = np.column_stack((np.log(p / (1 - p)), np.eye(5)[states], vote, median, support))
            inclusion = expit(((features - config["mean"]) / config["scale"]) @ config["coefficients"] + config["intercepts"])
            proposed = scores >= threshold
            removal = proposed & (states < 3) & (inclusion < remove_limit)
            omission = ~proposed & ((scores >= .10) | (states >= 3)) & (inclusion >= add_limit)
            for j in np.flatnonzero(removal | omission):
                results[sid].append({"element": elements[j], "action": "Check possible false positive" if removal[j] else "Check possible omission",
                                     "score": float(scores[j]), "physical": PHYSICAL_STATES[states[j]],
                                     "collective_score": float(inclusion[j]), "peer_vote": float(vote[j]),
                                     "peer_median": float(median[j]), "peer_support": float(support[j])})
    return {"model": model, "threshold": threshold, "alerts": results, "notices": notices,
            "group_sizes": {group: len(members) for group, members in groups.items()}}
