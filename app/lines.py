"""Line energies and excitation weights shared by fitting and simulation."""

from functools import lru_cache
from pathlib import Path
import json

from .excitation import calculate_line_weights, mo_excitation_profile


ASSETS = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=1)
def catalogue():
    return json.loads((ASSETS / "kl_catalog.json").read_text(encoding="utf-8"))["lines"]


class LineLibrary:
    def __init__(self):
        self.catalog_lines = catalogue()
        self.source_energies, self.source_weights = mo_excitation_profile()
        self.weights = {}
        groups = ("Kalpha", "Kbeta", "Lalpha", "Lbeta", "Lgamma")
        self.line_groups = {
            (line["element"], line["energy_keV"]): next(
                (group for group in groups if line["display_name"].startswith(group)), "other"
            )
            for line in self.catalog_lines
        }

    def available_elements(self):
        return list(dict.fromkeys(line["element"] for line in self.catalog_lines
                                  if line["element"] != "Ar" and line["production_data_available"]))

    def get_lines(self, element, family="KL"):
        if family not in ("K", "L", "KL"):
            raise ValueError("Family must be K, L or KL.")
        if element not in self.weights:
            self.weights[element] = calculate_line_weights(
                element, self.catalog_lines, self.source_energies, self.source_weights
            )
        lines = [(energy, weight) for energy, weight, group in self.weights[element]
                 if family == "KL" or family == group]
        if not lines:
            raise ValueError(f"No excited {family} line for {element} in 1–16 keV.")
        return lines
