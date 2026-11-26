from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).parent
TEAL = "#00796F"
INK = "#172C36"
SUBTLE = "#E8F3F1"
NEUTRAL = "#F3F5F6"
LINE = "#5A747A"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "svg.fonttype": "none"})
fig, ax = plt.subplots(figsize=(10.6, 6.7))
ax.set_xlim(0, 13)
ax.set_ylim(0, 8.7)
ax.axis("off")


def box(x, y, w, h, label, *, face="white", edge=LINE, color=INK, bold=False):
    patch = FancyBboxPatch(
        (x-w/2, y-h/2), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.10",
        linewidth=1.05, edgecolor=edge, facecolor=face,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(x, y, label, ha="center", va="center",
            color=color, fontsize=10.6, weight="semibold" if bold else "normal",
            linespacing=1.25, zorder=4)
    return (x, y, w, h)


def arrow(start, end, *, color=LINE, style="-", z=2):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13,
        color=color, linewidth=1.25, linestyle=style,
        shrinkA=0, shrinkB=0, zorder=z,
    ))


def vertical(a, b, *, color=LINE):
    arrow((a[0], a[1]-a[3]/2), (b[0], b[1]+b[3]/2), color=color)


# Offline workflow: the simulator uses instrument-informed response ranges and
# a background library; the classifiers share the model-input preprocessing.
ax.text(1.91, 8.33, "TRAINING", ha="center", va="center",
        fontsize=12, color=TEAL, weight="bold")
ax.text(8.38, 8.33, "EXPERIMENTAL SPECTRUM ANALYSIS", ha="center", va="center",
        fontsize=12, color=TEAL, weight="bold")
ax.plot([4.05, 4.05], [3.55, 8.12], color="#D2DBDD", linewidth=0.9, zorder=1)

t1 = box(1.91, 7.39, 3.48, .72, "Background templates and\ninstrument response estimates")
t2 = box(1.91, 6.36, 3.48, .72, "Synthetic spectrum generator", face=SUBTLE, edge=TEAL, bold=True)
t3 = box(1.91, 5.33, 3.48, .72, "Labeled synthetic spectra")
t4 = box(1.91, 4.19, 3.48, .83, "Model preprocessing\nSNIP, log, normalize")
t5 = box(1.91, 3.02, 3.48, 1.07, "Training and validation\nLogistic regression, CNN, ViT\nHybrid CNN–ViT",
         face=SUBTLE, edge=TEAL, bold=True)
for a, b in zip([t1,t2,t3,t4],[t2,t3,t4,t5]):
    vertical(a,b)

# Experimental inference: maintain separated model and physical routes.
a1 = box(8.38, 7.39, 4.18, .72, "Raw XRF spectrum (channels)")
a2 = box(8.38, 6.36, 4.18, .72, "Energy calibration\nAutomatic Ar/Mo or manual", face=SUBTLE, edge=TEAL)
a3 = box(8.38, 5.33, 4.18, .72, "Calibrated spectrum (counts vs energy)")
vertical(a1,a2)
vertical(a2,a3)

left = 6.32
right = 10.49
b1 = box(left, 4.19, 3.52, .83, "Model preprocessing\nRebin, SNIP, log, normalize", face=NEUTRAL)
c1 = box(right, 4.19, 3.96, .83, "SNIP background estimation\nPeak and shoulder detection", face=NEUTRAL)
b2 = box(left, 3.02, 3.52, .85, "Element classification\n87 element scores", face=SUBTLE, edge=TEAL, bold=True)
c2 = box(right, 3.02, 3.96, .85, "Physical spectral verification\nK/L line families and artefacts", face=SUBTLE, edge=TEAL, bold=True)

# Branching connectors
split_y = 4.79
ax.plot([a3[0], a3[0]], [a3[1]-a3[3]/2, split_y], color=LINE, linewidth=1.25, zorder=2)
ax.plot([left, right], [split_y, split_y], color=LINE, linewidth=1.25, zorder=2)
arrow((left, split_y), (left,b1[1]+b1[3]/2))
arrow((right, split_y), (right,c1[1]+c1[3]/2))
vertical(b1,b2)
vertical(c1,c2)

# Transfer trained weights; not a runtime dependence on the generator.
arrow((t5[0]+t5[2]/2, t5[1]), (b2[0]-b2[2]/2,b2[1]),
      color=TEAL, style="--")
ax.text(4.10, 3.18, "Trained\nweights", ha="center", va="bottom",
        fontsize=8.0, color=TEAL, linespacing=1.1)

m1 = box(8.38, 1.72, 6.05, .77, "Element proposals and physical evidence", face=SUBTLE, edge=TEAL, bold=True)
join_y = 2.38
for source in (b2,c2):
    ax.plot([source[0],source[0]], [source[1]-source[3]/2, join_y],
            color=LINE, linewidth=1.25, zorder=2)
ax.plot([left,right],[join_y,join_y], color=LINE, linewidth=1.25, zorder=2)
arrow((8.38,join_y), (8.38,m1[1]+m1[3]/2))
m2 = box(8.38, .59, 6.05, .89, "Physically supported candidates\nand ambiguous features for review",
         face=TEAL, edge=TEAL, color="white", bold=True)
vertical(m1,m2,color=TEAL)

fig.subplots_adjust(left=.015,right=.985,top=.98,bottom=.02)
fig.savefig(OUT / "architecture_xrfai.png", dpi=350, facecolor="white")
# An editable vector source for later illustration edits.
fig.savefig(OUT / "architecture_xrfai.svg", facecolor="white")
fig.savefig(OUT / "architecture_xrfai.pdf", facecolor="white")
plt.close(fig)
