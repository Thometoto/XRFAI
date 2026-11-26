"""Two-point calibration and experimental reference search for the lab profile.

Energies: LBNL X-Ray Data Booklet, K-alpha-1 and K-beta-1, in keV.
https://xdb.lbl.gov/Section1/Periodic_Table/{Ar,Mo,Cu}_Web_data.htm
"""
import math

if __package__:
    from .spectrum import validate_counts
else:
    from spectrum import validate_counts

REFERENCE_ENERGIES = {"Ar": 2.95770, "Mo": 17.47934, "Cu": 8.04778}
TUBE_BETA_ENERGIES = {"Mo": 19.60830, "Cu": 8.90529}
LABORATORY_PROFILE = {"channels": 4096, "gain": 0.00505, "offset": -0.035}


def linear_calibration(channel1, energy1, channel2, energy2, channels):
    values = (channel1, energy1, channel2, energy2, channels)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("Enter both channels and reference energies.")
    if channels < 2 or min(channel1, channel2) < 0 or max(channel1, channel2) >= channels:
        raise ValueError("Both reference channels must be inside the measured spectrum.")
    if min(energy1, energy2) <= 0 or channel1 == channel2 or energy1 == energy2:
        raise ValueError("Choose two distinct channel positions and positive reference energies.")
    gain = (energy2 - energy1) / (channel2 - channel1)
    offset = energy1 - gain * channel1
    if not math.isfinite(gain) or not math.isfinite(offset) or gain <= 0:
        raise ValueError("Invalid calibration coefficients.")
    return {"gain": gain, "offset": offset}


def _smooth(counts):
    return [sum(counts[max(0, i - 2):i + 3]) / len(counts[max(0, i - 2):i + 3])
            for i in range(len(counts))]


def reference_candidates(counts, low, high, minimum_significance=6, smoothed=None):
    smoothed = _smooth(counts) if smoothed is None else smoothed
    found = []
    low, high = max(32, math.ceil(low)), min(len(counts) - 33, math.floor(high))
    for i in range(low, high + 1):
        if smoothed[i] < smoothed[i - 1] or smoothed[i] <= smoothed[i + 1]:
            continue
        left, right = i - 1, i + 1
        for j in range(i - 30, i):
            if smoothed[j] < smoothed[left]:
                left = j
        for j in range(i + 1, i + 31):
            if smoothed[j] < smoothed[right]:
                right = j
        baseline = max(smoothed[left], smoothed[right])
        height = smoothed[i] - baseline
        significance = height * math.sqrt(5) / math.sqrt(max(1, smoothed[i] + baseline))
        if height <= 0 or significance < minimum_significance:
            continue
        l, r = i, i
        while l > left and smoothed[l] > baseline + height / 2:
            l -= 1
        while r < right and smoothed[r] > baseline + height / 2:
            r += 1
        width = r - l
        if not 8 <= width <= 60:
            continue
        y0, y1, y2 = smoothed[i - 1:i + 2]
        denominator = y0 - 2 * y1 + y2
        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denominator)) if denominator < 0 else 0
        found.append({"channel": i + delta, "significance": significance, "width": width, "height": height})
    separated = []
    for peak in sorted(found, key=lambda item: item["significance"], reverse=True):
        if all(abs(other["channel"] - peak["channel"]) > max(other["width"], peak["width"]) for other in separated):
            separated.append(peak)
    return separated


def automatic_calibration(counts, source):
    validate_counts(counts)
    if len(counts) != LABORATORY_PROFILE["channels"]:
        raise ValueError("Automatic calibration supports the laboratory's 4096-channel profile only. Use manual calibration.")
    if source not in ("Mo", "Cu"):
        raise ValueError("Select a supported excitation source.")
    ar_energy, tube_energy = REFERENCE_ENERGIES["Ar"], REFERENCE_ENERGIES[source]
    nominal_gain, nominal_offset = LABORATORY_PROFILE["gain"], LABORATORY_PROFILE["offset"]
    smoothed = _smooth(counts)

    def find_near(energy, half_window):
        return reference_candidates(counts, (energy - half_window - nominal_offset) / nominal_gain,
                                    (energy + half_window - nominal_offset) / nominal_gain,
                                    smoothed=smoothed)

    argon = find_near(ar_energy, 0.28)
    tube = find_near(tube_energy, 0.45 if source == "Mo" else 0.30)
    if not argon or not tube:
        missing = "Ar" if not argon else source + " Kα"
        raise ValueError(f"Automatic calibration stopped: {missing} is not clearly detected. Use manual calibration.")
    options = []
    for ar in argon:
        for alpha in tube:
            result = linear_calibration(ar["channel"], ar_energy, alpha["channel"], tube_energy, len(counts))
            if abs(result["gain"] / nominal_gain - 1) > 0.08 or abs(result["offset"]) > 0.25:
                continue
            beta_energy = TUBE_BETA_ENERGIES[source]
            beta_channel = (beta_energy - result["offset"]) / result["gain"]
            tolerance = 0.10
            beta_candidates = reference_candidates(counts, beta_channel - tolerance / result["gain"],
                                                  beta_channel + tolerance / result["gain"], 5, smoothed)
            beta = beta_candidates[0] if beta_candidates else None
            residual = result["offset"] + result["gain"] * beta["channel"] - beta_energy if beta else None
            if beta and abs(residual) > tolerance:
                continue
            options.append({**result, "ar": ar, "alpha": alpha, "beta": beta,
                            "beta_residual": residual, "score": min(ar["significance"], alpha["significance"])})
    options.sort(key=lambda item: item["score"], reverse=True)
    if not options:
        raise ValueError("Automatic calibration stopped: references are inconsistent with the laboratory profile. Use manual calibration.")
    if len(options) > 1 and options[1]["score"] >= 0.6 * options[0]["score"]:
        raise ValueError("Automatic calibration stopped: several reference assignments are plausible. Use manual calibration.")
    return options[0]


def calibrate_spectrum(counts, mode="automatic", source="Mo", environment="air", references=None):
    """Return a calibrated energy axis and reference metadata for the interface."""
    validate_counts(counts)
    if source not in ("Mo", "Cu") or environment != "air":
        raise ValueError("Supported profiles are Mo/Air and Cu/Air.")
    if mode == "automatic":
        result = automatic_calibration(counts, source)
        references = [{"channel": result["ar"]["channel"], "energy": REFERENCE_ENERGIES["Ar"], "label": "Ar"},
                      {"channel": result["alpha"]["channel"], "energy": REFERENCE_ENERGIES[source], "label": source}]
        diagnostics = {"beta_residual_keV": result["beta_residual"], "independently_validated": False}
    elif mode == "manual":
        if not isinstance(references, list) or len(references) != 2 or any(not isinstance(ref, dict) for ref in references):
            raise ValueError("Provide two manual channel/energy references.")
        result = linear_calibration(references[0].get("channel"), references[0].get("energy"),
                                    references[1].get("channel"), references[1].get("energy"), len(counts))
        references = [{"channel": ref["channel"], "energy": ref["energy"], "label": str(i + 1)} for i, ref in enumerate(references)]
        diagnostics = {"independently_validated": False}
    else:
        raise ValueError("Select automatic or manual calibration.")
    energies = [result["offset"] + result["gain"] * channel for channel in range(len(counts))]
    if any(not math.isfinite(energy) for energy in energies):
        raise ValueError("Calibration produces an invalid energy axis.")
    return {"mode": mode, "gain": result["gain"], "offset": result["offset"],
            "energies": energies, "references": references, "diagnostics": diagnostics}
