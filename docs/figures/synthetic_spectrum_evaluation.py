"""Illustrative comparison with development calibrants, not an independent test."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import ndtr
from pybaselines import Baseline

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
sys.path.insert(0, str(args.project))

from app.calibration import calibrate_spectrum
from app.spectrum import read_raw_spectrum
from app.identification import rebin_spectrum
from training.simulator import RealisticGenerator

ENERGY = np.linspace(1., 16., 1501)
COMPONENTS = [("Fe", 6_000_000), ("Cr", 7_000), ("Ni", 4_200), ("Cu", 7_700)]
SEED = 99126
N = 100


def background(counts):
    transformed = np.log1p(np.log1p(np.sqrt(counts + 1)))
    fit, _ = Baseline(x_data=ENERGY).snip(
        transformed, max_half_window=25, decreasing=True,
        smooth_half_window=3, filter_order=2,
    )
    return np.maximum(np.expm1(np.expm1(fit))**2 - 1, 0)


def local_peak(counts, reference, lo, hi):
    # A descriptive Gaussian fit with a nonnegative linear continuum.
    selected = (ENERGY >= lo) & (ENERGY <= hi)
    x, y = ENERGY[selected], counts[selected]
    t = (x-lo)/(hi-lo)
    def profile(x, area, center, width, left, right):
        sigma = width/2.35482
        return area*(ndtr((x+.005-center)/sigma)-ndtr((x-.005-center)/sigma))+left*(1-t)+right*t
    baseline = max(float(np.percentile(y, 10)), 0.1)
    peak_area = max(float(np.maximum(y-baseline, 0).sum()), 1.)
    center = float(np.clip(x[np.argmax(y)], reference-.059, reference+.059))
    p, _ = curve_fit(
        profile, x, y, p0=[peak_area, center, .14, baseline, baseline],
        sigma=np.sqrt(np.maximum(y, 1)), maxfev=20000,
        bounds=([0, reference-.06, .05, 0, 0],
                [np.inf, reference+.06, .30, np.inf, np.inf]),
    )
    return dict(area=float(p[0]), center_keV=float(p[1]), fwhm_eV=float(p[2]*1000))


def iron_summary(counts):
    a = local_peak(counts, 6.4039, 6.12, 6.70)
    b = local_peak(counts, 7.0580, 6.85, 7.30)
    return dict(alpha_center_keV=a["center_keV"], alpha_fwhm_eV=a["fwhm_eV"],
                beta_center_keV=b["center_keV"], beta_fwhm_eV=b["fwhm_eV"],
                beta_alpha_ratio=b["area"]/a["area"])


real_counts = {}
real_summary = {}
for sample in ["SS431","SS432","SS433","SS434","SS435","SS451","SS452"]:
    raw = read_raw_spectrum((args.data/f"{sample}-15mn.txt").read_bytes())
    calibration = calibrate_spectrum(raw)
    counts = rebin_spectrum(raw, calibration["energies"], ENERGY)
    real_counts[sample] = counts
    real_summary[sample] = iron_summary(counts)

with np.load(args.project/"training/local/backgrounds.npz", allow_pickle=False) as data:
    assert np.array_equal(data["energy"], ENERGY)
    generator = RealisticGenerator(data["validation"], SEED)

simulated = np.asarray([generator.generate(COMPONENTS)[0] for _ in range(N)])
simulated_net = np.asarray([row-background(row) for row in simulated])
measured = real_counts["SS452"]
measured_background = background(measured)
measured_net = measured-measured_background
simulated_summary = [iron_summary(row) for row in simulated]

summary = {}
for field in simulated_summary[0]:
    real_values = [row[field] for row in real_summary.values()]
    sim_values = [row[field] for row in simulated_summary]
    summary[field] = dict(real_min=float(np.min(real_values)),
                          real_median=float(np.median(real_values)),
                          real_max=float(np.max(real_values)),
                          synthetic_p05=float(np.percentile(sim_values,5)),
                          synthetic_median=float(np.median(sim_values)),
                          synthetic_p95=float(np.percentile(sim_values,95)))
    print(field, summary[field])

args.output.mkdir(parents=True, exist_ok=True)
result = {
    "seed":SEED, "synthetic_realizations":N, "components_nominal_counts":COMPONENTS,
    "backgrounds":"validation templates",
    "measurement":"SS452", "real_calibrants":real_summary, "summary":summary,
    "limitations":"Development comparison. Fixed nominal areas were previously chosen for a controlled SS452-like Fe/Cr/Ni/Cu mixture, not fitted concentrations. Other elements are not simulated. Fe widths are descriptive Gaussian fits to rebinned counts; no experimental detection limit or independent model validation.",
}
(args.output/"synthetic_spectrum_evaluation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

plt.rcParams.update({"font.size":10.5,"axes.labelsize":11,"axes.titlesize":11.5,
                     "legend.fontsize":9,"font.family":"DejaVu Sans","svg.fonttype":"none"})
fig, axes = plt.subplots(2,2,figsize=(11,7.4),layout="constrained")
color="#00796F"
real_color="#283640"

def draw(ax, measured, simulations, label, minimum, maximum, log=False):
    p05, median, p95 = np.percentile(simulations,[5,50,95],axis=0)
    if log:
        # Display nonpositive counts just below one count on the logarithmic axis.
        p05,median,p95 = [np.maximum(y,.8) for y in (p05,median,p95)]
        measured = np.maximum(measured,.8)
        ax.set_yscale("log")
    ax.fill_between(ENERGY,p05,p95,color=color,alpha=.19,label="Synthetic 5–95% interval",linewidth=0)
    ax.plot(ENERGY,median,color=color,linewidth=1.2,label="Synthetic median")
    ax.plot(ENERGY,measured,color=real_color,linewidth=1.0,label="Measured SS452")
    ax.set_xlim(minimum,maximum)
    if not log:
        selected = (ENERGY >= minimum) & (ENERGY <= maximum)
        y_min = min(0.,float(p05[selected].min()),float(measured[selected].min()))
        y_max = max(float(p95[selected].max()),float(measured[selected].max()))
        margin = .06 * max(y_max-y_min,1.)
        ax.set_ylim(y_min-margin,y_max+margin)
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel(label)
    ax.grid(alpha=.18,linewidth=.5)
    ax.spines[["top","right"]].set_visible(False)

draw(axes[0,0],measured,simulated,"Counts per 0.01 keV bin",1,16,log=True)
axes[0,0].set_title("(a) Full spectrum",loc="left",fontweight="bold")
axes[0,0].legend(loc="upper right",frameon=False)
draw(axes[0,1],measured_net,simulated_net,"Net counts per bin",6.1,7.32)
axes[0,1].set_title("(b) Fe Kα and Kβ",loc="left",fontweight="bold")
draw(axes[1,0],measured_net,simulated_net,"Net counts per bin",5.1,6.08)
axes[1,0].set_title("(c) Cr / Fe escape region",loc="left",fontweight="bold")
draw(axes[1,1],measured_net,simulated_net,"Net counts per bin",7.34,9.2)
axes[1,1].set_title("(d) Ni and Cu regions",loc="left",fontweight="bold")
fig.savefig(args.output/"synthetic_spectrum_evaluation.png",dpi=350,facecolor="white")
fig.savefig(args.output/"synthetic_spectrum_evaluation.svg",facecolor="white")
plt.close(fig)
