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
fig, ax = plt.subplots(figsize=(10.6, 8.7))
ax.set_xlim(0, 13)
ax.set_ylim(0, 11.3)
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
ax.text(1.91, 10.93, "TRAINING", ha="center", va="center",
        fontsize=12, color=TEAL, weight="bold")
ax.text(8.38, 10.93, "EXPERIMENTAL SPECTRUM ANALYSIS", ha="center", va="center",
        fontsize=12, color=TEAL, weight="bold")
for low, high in ((6.35, 10.72), (2.68, 5.12), (.72, 1.48)):
    ax.plot([4.05, 4.05], [low, high], color="#D2DBDD", linewidth=0.9, zorder=1)

t1 = box(1.91, 9.99, 3.48, .72, "Background templates and\ninstrument response estimates")
t2 = box(1.91, 8.96, 3.48, .72, "Synthetic spectrum generator", face=SUBTLE, edge=TEAL, bold=True)
t3 = box(1.91, 7.93, 3.48, .72, "Labeled synthetic spectra")
t4 = box(1.91, 6.79, 3.48, .83, "Model preprocessing\nSNIP, log, normalize")
t5 = box(1.91, 5.62, 3.48, 1.07, "Training and validation\nLogistic regression, CNN, ViT\nHybrid CNN–ViT",
         face=SUBTLE, edge=TEAL, bold=True)
for a, b in zip([t1,t2,t3,t4],[t2,t3,t4,t5]):
    vertical(a,b)

# Experimental inference: maintain separated model and physical routes.
a1 = box(8.38, 9.99, 4.18, .72, "Raw XRF spectrum (channels)")
a2 = box(8.38, 8.96, 4.18, .72, "Energy calibration\nAutomatic Ar/Mo or manual", face=SUBTLE, edge=TEAL)
a3 = box(8.38, 7.93, 4.18, .72, "Calibrated spectrum (counts vs energy)")
vertical(a1,a2)
vertical(a2,a3)

left = 6.32
right = 10.49
b1 = box(left, 6.79, 3.52, .83, "Model preprocessing\nRebin, SNIP, log, normalize", face=NEUTRAL)
c1 = box(right, 6.79, 3.96, .83, "SNIP background estimation\nPeak and shoulder detection", face=NEUTRAL)
b2 = box(left, 5.62, 3.52, .85, "Element classification\n87 element scores", face=SUBTLE, edge=TEAL, bold=True)
c2 = box(right, 5.62, 3.96, .85, "Physical spectral verification\nK/L line families and artefacts", face=SUBTLE, edge=TEAL, bold=True)

# Branching connectors
split_y = 7.39
ax.plot([a3[0], a3[0]], [a3[1]-a3[3]/2, split_y], color=LINE, linewidth=1.25, zorder=2)
ax.plot([left, right], [split_y, split_y], color=LINE, linewidth=1.25, zorder=2)
arrow((left, split_y), (left,b1[1]+b1[3]/2))
arrow((right, split_y), (right,c1[1]+c1[3]/2))
vertical(b1,b2)
vertical(c1,c2)

# Transfer trained weights; not a runtime dependence on the generator.
arrow((t5[0]+t5[2]/2, t5[1]), (b2[0]-b2[2]/2,b2[1]),
      color=TEAL, style="--")
ax.text(4.10, 5.78, "Trained\nweights", ha="center", va="bottom",
        fontsize=8.0, color=TEAL, linespacing=1.1)

m1 = box(8.38, 4.32, 6.05, .77, "Element proposals and physical evidence", face=SUBTLE, edge=TEAL, bold=True)
join_y = 4.98
for source in (b2,c2):
    ax.plot([source[0],source[0]], [source[1]-source[3]/2, join_y],
            color=LINE, linewidth=1.25, zorder=2)
ax.plot([left,right],[join_y,join_y], color=LINE, linewidth=1.25, zorder=2)
arrow((8.38,join_y), (8.38,m1[1]+m1[3]/2))
# Train a separate supervisor with frozen neural classifiers on synthetic campaigns.
t6 = box(1.91, 3.25, 3.48, .90, "Labeled synthetic campaigns\nScores and physical states")
t7 = box(1.91, 2.00, 3.48, .88, "Train campaign supervisors\nLogistic regression", face=SUBTLE, edge=TEAL, bold=True)
vertical(t5,t6)
ax.text(1.91, 4.39, "Fixed neural classifiers", ha="center", va="center", color=LINE,
        fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=5)
vertical(t6,t7)

# Optional collective review after each spectrum has been analyzed independently.
campaign = box(left, 3.25, 3.52, .90, "Comparable spectra\nNeural scores + physical states", face=NEUTRAL)
single = box(right, 3.25, 3.96, .90, "Single spectrum\nIndividual analysis results", face=NEUTRAL)
split_y = 3.79
ax.plot([m1[0], m1[0]], [m1[1]-m1[3]/2, split_y], color=LINE, linewidth=1.25, zorder=2)
ax.plot([left, right], [split_y, split_y], color=LINE, linewidth=1.25, zorder=2)
arrow((left,split_y), (left, campaign[1]+campaign[3]/2))
arrow((right,split_y), (right, single[1]+single[3]/2))

supervisor = box(left, 2.00, 3.52, .88, "Collective supervision\nReview suggestions", face=SUBTLE, edge=TEAL, bold=True)
vertical(campaign,supervisor)
arrow((t7[0]+t7[2]/2, t7[1]), (supervisor[0]-supervisor[2]/2,supervisor[1]), color=TEAL, style="--")
ax.text(4.10, 2.16, "Trained\nweights", ha="center", va="bottom", fontsize=8, color=TEAL, linespacing=1.1)

m2 = box(8.38, .65, 6.05, .89, "Element proposals, physical evidence\nand suggestions for user review",
         face=TEAL, edge=TEAL, color="white", bold=True)
join_y = 1.34
for source in (supervisor,single):
    ax.plot([source[0],source[0]], [source[1]-source[3]/2,join_y], color=LINE, linewidth=1.25, zorder=2)
ax.plot([left,right],[join_y,join_y], color=LINE, linewidth=1.25, zorder=2)
arrow((8.38,join_y), (8.38,m2[1]+m2[3]/2), color=TEAL)

fig.subplots_adjust(left=.015,right=.985,top=.98,bottom=.02)
fig.savefig(OUT / "architecture_xrfai.png", dpi=350, facecolor="white")
# An editable vector source for later illustration edits.
fig.savefig(OUT / "architecture_xrfai.svg", facecolor="white")
fig.savefig(OUT / "architecture_xrfai.pdf", facecolor="white")
plt.close(fig)
