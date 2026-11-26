"""Select the analysis range while preserving the original calibrated spectrum."""
import math
if __package__:
    from .spectrum import validate_counts
else:
    from spectrum import validate_counts


def select_energy_range(counts, energies, minimum=0.3, maximum=16.0):
    validate_counts(counts)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (minimum, maximum)):
        raise ValueError("Enter valid energy limits.")
    if minimum < 0 or maximum <= minimum:
        raise ValueError("The maximum energy must exceed the nonnegative minimum energy.")
    if not isinstance(energies, list) or len(energies) != len(counts):
        raise ValueError("The energy axis must match the measured counts.")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in energies):
        raise ValueError("The energy axis must contain finite numbers.")
    if any(b <= a for a, b in zip(energies, energies[1:])):
        raise ValueError("The energy axis must be strictly increasing.")
    channels = [i for i, energy in enumerate(energies) if minimum <= energy <= maximum]
    if len(channels) < 2:
        raise ValueError("Select a range containing at least two measured points.")
    return {"channels": channels, "energies": [energies[i] for i in channels],
            "counts": [counts[i] for i in channels], "minimum_keV": minimum, "maximum_keV": maximum}
