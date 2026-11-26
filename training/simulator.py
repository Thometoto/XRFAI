"""Simulate K/L spectra in detected counts, not elemental concentrations."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from scipy.special import ndtr
from scipy.stats import exponnorm

from app.lines import LineLibrary


class RealisticGenerator:
    def __init__(self, backgrounds, seed=42, resolution_slope=.0017):
        self.rng = np.random.default_rng(seed)
        self.noise_rng = np.random.default_rng(seed + 1000003)
        self.energy = np.linspace(1., 16., 1501)
        self.backgrounds = np.asarray(backgrounds, dtype=float)
        if self.backgrounds.ndim != 2 or self.backgrounds.shape[1] != 1501:
            raise ValueError("Background library must have 1501 bins.")
        if not np.isfinite(self.backgrounds).all() or (self.backgrounds < 0).any():
            raise ValueError("Invalid background library.")

        self.atomic = LineLibrary()
        self.elements = self.atomic.available_elements()
        self.groups = ["Kalpha", "Kbeta", "Lalpha", "Lbeta", "Lgamma", "other"]
        self.resolution_slope = resolution_slope
        self.templates = {}
        self.escapes = {}
        for element in [*self.elements, "Ar"]:
            primary = np.zeros((6, 1501))
            escape = np.zeros_like(primary)
            lines = self.atomic.get_lines(element, "KL")
            total = sum(weight for _, weight in lines)
            for energy, weight in lines:
                group = self.atomic.line_groups[(element, energy)]
                column = self.groups.index(group)
                primary[column] += weight / total * self.gaussian(energy, self.base_width(energy))
                if energy > 1.84:
                    daughter = energy - 1.73998
                    escape[column] += weight / total * self.gaussian(daughter, self.base_width(daughter))
            self.templates[element] = primary
            self.escapes[element] = escape
        self.fe_bank = [self.fe_response() for _ in range(48)]

    def base_width(self, energy):
        return np.sqrt(max(.001, .10**2 + self.resolution_slope * (energy - 5.9)))

    def gaussian(self, center, width):
        sigma = width / 2.35482
        return ndtr((self.energy + .005 - center) / sigma) - ndtr((self.energy - .005 - center) / sigma)

    def low_tail(self, center, width, tau):
        sigma = width / 2.35482
        return (
            exponnorm.cdf(-(self.energy - .005), tau / sigma, loc=-center, scale=sigma)
            - exponnorm.cdf(-(self.energy + .005), tau / sigma, loc=-center, scale=sigma)
        )

    def fe_response(self):
        # Empirical Fe response ranges estimated from the development calibrants.
        rng = self.rng
        primary = self.templates["Fe"].copy()
        lines = self.atomic.get_lines("Fe", "K")
        total = sum(weight for _, weight in lines)
        for column, group in enumerate(["Kalpha", "Kbeta"]):
            fraction = rng.uniform(.008, .020) if column == 0 else 0.
            broad_width = rng.uniform(.28, .45)
            tail_fraction = rng.uniform(.002, .010) if column == 0 else rng.uniform(.05, .14)
            tau = rng.uniform(.06, .18)
            curve = np.zeros(1501)
            for energy, weight in lines:
                if self.atomic.line_groups[("Fe", energy)] != group:
                    continue
                width = self.base_width(energy)
                if column == 1:
                    width = np.sqrt(width**2 + .0006)
                curve += weight / total * (
                    (1 - fraction - tail_fraction) * self.gaussian(energy, width)
                    + fraction * self.gaussian(energy, broad_width)
                    + tail_fraction * self.low_tail(energy, width, tau)
                )
            primary[column] = curve
        return primary

    def warp(self, spectrum, gain, offset):
        edges = np.r_[self.energy - .005, self.energy[-1] + .005]
        cumulative = np.r_[0., np.cumsum(spectrum)]
        return np.maximum(np.diff(np.interp((edges - offset) / gain, edges, cumulative)), 0.)

    def random_components(self):
        rng = self.rng
        draw = rng.random()
        count = int(rng.integers(1, 7))
        if draw < .07:
            return []
        if draw < .22:
            chosen = rng.choice(self.elements, size=1, replace=False)
            return [(str(chosen[0]), float(10**rng.uniform(3, 6.5)))]
        if draw < .58:
            chosen = rng.choice(self.elements, size=count, replace=False)
            return [(str(element), float(10**rng.uniform(2.7, 6.2))) for element in chosen]

        matrix = "Fe" if draw < .85 else str(rng.choice(self.elements))
        main = float(10**rng.uniform(5.5, 7.1))
        count = int(rng.integers(1, 9))
        minors = rng.choice([element for element in self.elements if element != matrix], size=count, replace=False)
        return [(matrix, main)] + [
            (str(element), float(main * 10**rng.uniform(-4, -.5))) for element in minors
        ]

    def generate(self, components=None, response=True):
        rng = self.rng
        if components is None:
            components = self.random_components()
        components = list(components)
        argon_area = float(10**rng.uniform(3, 4))
        all_components = [*components, ("Ar", argon_area)]

        # Vary resolution, artefacts and residual calibration errors.
        sigma = np.sqrt(rng.uniform(.120, .160)**2 - .10**2) / 2.35482 / .01
        escape_fraction = 0. if rng.random() < .15 else rng.uniform(.0015, .006)
        paired_fraction = 0. if rng.random() < .25 else rng.uniform(0., .006)
        gain = 1 + rng.uniform(-.0015, .0015)
        offset = rng.uniform(-.025, .025)

        contributions = []
        primary_total = np.zeros(1501)
        for element, area in all_components:
            group_scales = np.exp(rng.normal(0, .22, size=6))
            group_scales[1] *= rng.uniform(1.04, 1.24) if element == "Fe" else 1.
            group_scales[3:5] *= np.exp(rng.normal(0, .25, size=2))
            bank_index = int(rng.integers(len(self.fe_bank))) if element == "Fe" else 0
            source = self.fe_bank[bank_index] if element == "Fe" and response else self.templates[element]
            efficiency = np.exp(-rng.uniform(0., .8) * (3 / self.energy)**3)
            primary = (group_scales @ source) * efficiency
            normalization = max(primary.sum(), 1e-20)
            primary *= area / normalization
            parent_efficiency = np.interp(self.energy + 1.73998, self.energy, efficiency)
            daughter = (group_scales @ self.escapes[element]) * parent_efficiency * area / normalization
            daughter = np.interp(self.energy - rng.uniform(-.020, -.008), self.energy, daughter, left=0, right=0)
            removed = escape_fraction * np.where(self.energy > 1.84, primary, 0.)
            component = gaussian_filter1d(primary - removed + escape_fraction * daughter, sigma, mode="constant")
            primary_total += component
            if element != "Ar":
                contributions.append(component)

        signal = primary_total
        total = signal.sum()
        if total and paired_fraction:
            probabilities = signal / total
            pair = np.maximum(fftconvolve(probabilities, probabilities), 0.)
            pair_energy = 2. + np.arange(len(pair)) * .01
            signal = (1 - paired_fraction) * signal + paired_fraction * total / 2 * np.interp(
                self.energy, pair_energy, pair, left=0, right=0
            )

        background = self.backgrounds[int(rng.integers(len(self.backgrounds)))].copy()
        t = (self.energy - 8.5) / 7.5
        background *= 10**rng.uniform(-.5, .5) * np.exp(rng.normal(0, .2) * t + rng.normal(0, .1) * t * t)
        expected = self.warp(signal + background, gain, offset)
        if rng.random() < .5:
            observed = self.noise_rng.poisson(expected).astype(float)
        else:
            # Approximate the correlation introduced by fractional rebinning.
            phase = rng.uniform(0., 1.)
            left = self.noise_rng.poisson(expected / 2)
            right = self.noise_rng.poisson(expected / 2)
            observed = left + (1 - phase) * right + phase * np.r_[0., right[:-1]]

        labels = np.zeros(len(self.elements), dtype=np.float32)
        mask = np.ones(len(self.elements), dtype=np.float32)
        for (element, _), contribution in zip(components, contributions):
            index = self.elements.index(element)
            labels[index] = 1
            contribution = self.warp((1 - paired_fraction) * contribution, gain, offset)
            snr2 = float(np.sum(contribution**2 / np.maximum(expected, 1.)))
            if snr2 < 25.:
                mask[index] = 0  # Weak positive labels are unknown, not absent.

        metadata = {
            "components": components,
            "escape_fraction": escape_fraction,
            "paired_fraction": paired_fraction,
            "gain": gain,
            "offset": offset,
        }
        return observed, labels, mask, metadata

    def dataset(self, size, response=True):
        counts, labels, masks = [], [], []
        for _ in range(size):
            spectrum, label, mask, _ = self.generate(response=response)
            counts.append(spectrum)
            labels.append(label)
            masks.append(mask)
        return np.asarray(counts, dtype=np.float32), np.asarray(labels), np.asarray(masks)
