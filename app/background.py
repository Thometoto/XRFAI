"""Baseline estimation using the maintained pybaselines implementations.

Fit the complete calibrated spectrum before selecting the output energy range.
This estimates a baseline; it does not identify a physical Compton component.
"""
import math
from statistics import median
import warnings

if __package__:
    from .processing import select_energy_range
else:
    from processing import select_energy_range


def display_linear_threshold(corrected):
    """Choose a visual symlog transition, not a detection or uncertainty limit.

    Balance peak dynamic range with a robust first-difference fluctuation scale.
    Round upward to 1/2/5 times a power of ten for a readable display setting.
    """
    if not corrected or any(not math.isfinite(value) for value in corrected):
        raise ValueError("Display scaling requires finite residual values.")
    differences = [b - a for a, b in zip(corrected, corrected[1:])]
    center = median(differences) if differences else 0
    noise = median(abs(value - center) for value in differences) / (0.67448975 * math.sqrt(2)) if differences else 0
    target = max(0.1, max(abs(value) for value in corrected) / 200, 3 * noise)
    power = 10 ** math.floor(math.log10(target))
    return next(factor * power for factor in (1, 2, 5, 10) if factor * power >= target)


def subtract_background(counts, energies, method="snip", minimum=0.3, maximum=16.0,
                        snip_half_window=0.25, arpls_lambda=1e6):
    selected = select_energy_range(counts, energies, minimum, maximum)
    if method not in ("snip", "arpls"):
        raise ValueError("Choose SNIP or arPLS.")
    if len(counts) < 9:
        raise ValueError("Background estimation needs at least nine measured channels.")
    try:
        import numpy as np
        from pybaselines import Baseline
    except ImportError as error:
        raise ImportError("Background libraries are missing. Launch XRFAI with its .venv Python, or install requirements.txt.") from error

    data = np.asarray(counts, dtype=float)
    x = np.asarray(energies, dtype=float)
    step = float(np.median(np.diff(x)))
    if not np.allclose(np.diff(x), step, rtol=1e-5, atol=1e-9):
        raise ValueError("Background estimation currently requires a uniformly calibrated energy axis.")
    if method == "snip":
        if type(snip_half_window) not in (int, float) or not math.isfinite(snip_half_window) or not 0.01 <= snip_half_window <= 2:
            raise ValueError("SNIP half-window must be between 0.01 and 2 keV.")
        half_window = max(1, round(snip_half_window / step))
        if half_window > (len(data) - 1) // 2:
            raise ValueError("The SNIP window is too large for this spectrum. Reduce the half-window.")
        parameters = {"half_window_keV": snip_half_window, "half_window_channels": half_window,
                      "decreasing": True, "smooth_half_window_channels": 3, "transform": "log-log-square-root", "filter_order": 2}
    else:
        if type(arpls_lambda) not in (int, float) or not math.isfinite(arpls_lambda) or not 1 <= arpls_lambda <= 1e12:
            raise ValueError("arPLS smoothing must be between 1 and 1e12.")
        parameters = {"lambda": arpls_lambda, "difference_order": 2, "max_iterations": 100, "tolerance": 0.001}

    converged, messages = True, []
    if np.ptp(data) == 0:
        baseline = data.copy()
    else:
        fitter = Baseline(x_data=x, check_finite=True)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            if method == "snip":
                transformed = np.log1p(np.log1p(np.sqrt(data + 1)))
                fitted, _ = fitter.snip(transformed, max_half_window=half_window, decreasing=True, smooth_half_window=3, filter_order=2)
                baseline = np.expm1(np.expm1(fitted))**2 - 1
            else:
                baseline, details = fitter.arpls(data, lam=arpls_lambda, diff_order=2, max_iter=100, tol=0.001)
                history = np.asarray(details.get("tol_history", []))
                converged = bool(history.size and np.isfinite(history[-1]) and history[-1] <= 0.001)
            messages.extend(str(item.message) for item in captured)
    if not np.all(np.isfinite(baseline)):
        raise ValueError("The baseline fit failed. Adjust the settings or choose the other method.")
    # A physical count baseline is nonnegative. Signed residuals are preserved.
    baseline = np.maximum(baseline, 0)
    channels = selected["channels"]
    background = baseline[channels]
    corrected = data[channels] - background
    if not converged:
        messages.append("arPLS did not converge. Adjust the smoothing parameter or choose SNIP.")
    return {**selected, "method": method, "background": background.tolist(), "corrected": corrected.tolist(),
            "parameters": parameters, "converged": converged, "warnings": messages,
            "display": {"linear_threshold_counts": display_linear_threshold(corrected.tolist()), "purpose": "display_only"},
            "fit_domain": {"points": len(data), "minimum_keV": energies[0], "maximum_keV": energies[-1]}}

