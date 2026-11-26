"""Exploratory relative excitation profile for a Mo tube at 50 kV.

This is not a calibrated tube spectrum. Low-energy attenuation is a smooth
empirical approximation. Mo L emission, absorption edges and detailed anode
self-absorption are omitted. No detector response is applied to this source.
"""

import numpy as np
import xraylib


def mo_excitation_profile(line_fraction=0.2, low_energy_scale=2.0):
    """Return photon energies (keV) and normalized photon weights.

    line_fraction is the photon fraction assigned to five selected Mo K lines,
    after the empirical attenuation. low_energy_scale is in keV. Both defaults
    are exploratory assumptions, not values measured on the instrument.

    Each returned weight is a photon fraction for a continuum bin or a discrete
    line, not a spectral density. Future excitation calculations use weighted
    sums of production cross sections, with no additional energy-bin factor.
    """
    if not 0 <= line_fraction <= 1 or low_energy_scale < 0:
        raise ValueError("Line fraction must be in [0, 1] and energy scale nonnegative.")

    # Kramers-like photon continuum, ending at 50 keV.
    energy = np.linspace(0.5, 50.0, 991)
    continuum = (50.0 - energy) / energy
    transmission = np.exp(-(low_energy_scale / energy) ** 3)
    continuum *= transmission
    continuum /= continuum.sum()

    # Selected characteristic K lines; intrinsic line widths are neglected.
    transitions = [
        xraylib.KA1_LINE, xraylib.KA2_LINE,
        xraylib.KB1_LINE, xraylib.KB3_LINE, xraylib.KB2_LINE,
    ]
    line_energy = np.array([xraylib.LineEnergy(42, line) for line in transitions])
    line_weights = np.array([xraylib.RadRate(42, line) for line in transitions])
    line_weights *= np.exp(-(low_energy_scale / line_energy) ** 3)
    line_weights /= line_weights.sum()

    source_energy = np.concatenate([energy, line_energy])
    source_weights = np.concatenate([
        (1 - line_fraction) * continuum,
        line_fraction * line_weights,
    ])

    order = np.argsort(source_energy)
    return source_energy[order], source_weights[order]



def calculate_line_weights(element, catalog_lines, source_energies, source_weights):
    """Return (energy, production weight, family) for the element's K/L lines.

    Source weights are photon fractions, not a density: no extra bin-width
    factor is applied. Production includes the cascades provided by xraylib.
    Air, detector efficiency and sample absorption are not included yet.
    """
    source_energies = np.asarray(source_energies, dtype=float)
    source_weights = np.asarray(source_weights, dtype=float)
    if source_energies.ndim != 1 or source_weights.shape != source_energies.shape:
        raise ValueError("Source energies and weights must be matching 1D arrays.")
    if (not np.isfinite(source_energies).all() or not np.isfinite(source_weights).all()
            or np.any(source_energies <= 0) or np.any(source_energies > 50)
            or np.any(source_weights < 0) or source_weights.sum() <= 0):
        raise ValueError("Invalid photon energies or weights for the 50 kV source.")
    source_weights = source_weights / source_weights.sum()

    lines = [line for line in catalog_lines
             if line["element"] == element and line["production_data_available"]]
    if not lines:
        raise ValueError(f"No supported K/L production data for {element}.")

    # Calculate each initial-shell contribution once, rather than per line.
    shell_production = {}
    atomic_number = xraylib.SymbolToAtomicNumber(element)
    for line in lines:
        shell_name = line["initial_shell"]
        if shell_name in shell_production:
            continue
        shell = getattr(xraylib, shell_name + "_SHELL")
        production = 0.0
        for energy, photons in zip(source_energies, source_weights):
            if energy <= line["edge_keV"] or photons == 0:
                continue
            try:
                cross_section = xraylib.CS_FluorShell_Kissel(atomic_number, shell, float(energy))
            except ValueError as error:
                # Kissel's threshold can differ slightly from EdgeEnergy.
                if "excitation energy too low" in str(error).lower():
                    continue
                raise
            production += photons * cross_section
        shell_production[shell_name] = production

    result = []
    for line in lines:
        weight = shell_production[line["initial_shell"]] * line["radiative_rate"]
        if weight > 0:
            result.append((line["energy_keV"], float(weight), line["family"]))
    if not result:
        raise ValueError(f"The supplied source does not excite supported lines for {element}.")
    return result


