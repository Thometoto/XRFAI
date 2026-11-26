"""Generate the complete SS452 workflow example with the unmodified app logic."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument("--measurement",type=Path,required=True)
parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
args=parser.parse_args()
sys.path.insert(0,str(args.project))

from app.calibration import calibrate_spectrum
from app.identification import identify_elements
from app.peaks import analyze_peaks
from app.spectrum import read_raw_spectrum

torch.set_num_threads(4)
counts=read_raw_spectrum(args.measurement.read_bytes())
calibration=calibrate_spectrum(counts)
prediction=identify_elements(counts,calibration["energies"],"vit")
analysis=analyze_peaks(counts,calibration["energies"])

peaks=analysis["peaks"]
proposals=[r for r in prediction["results"] if r["score"]>=prediction["threshold"]]
summary=[]
for p in peaks:
    automatic=[c["label"] for c in p["candidates"] if c["key"] in p["automatic_choices"]]
    plausible=[c["label"] for c in p["candidates"] if c.get("physical_status")!="not_supported" and not c.get("included_in")]
    summary.append({"id":p["id"],"energy_keV":p["energy_keV"],"origin":p["origin"],
                    "status":p["status"],"automatic":automatic,"plausible":plausible})
    print(p["id"],round(p["energy_keV"],4),p["status"],automatic)

args.output.mkdir(parents=True,exist_ok=True)
(args.output/"complete_identification_workflow.json").write_text(json.dumps({
    "measurement":args.measurement.name,
    "calibration":{"gain_keV_per_channel":calibration["gain"],"offset_keV":calibration["offset"],"references":calibration["references"]},
    "model":"ViT","threshold":prediction["threshold"],"model_proposals":proposals,
    "all_model_scores":prediction["results"],
    "features":summary,"physical_diagnostics":peaks,"settings":analysis["settings"],
},indent=2,ensure_ascii=False),encoding="utf-8")

plt.rcParams.update({"font.size":10.5,"axes.labelsize":11,"axes.titlesize":11.5,
                     "legend.fontsize":9.5,"font.family":"DejaVu Sans","svg.fonttype":"none"})
fig,axes=plt.subplots(2,1,figsize=(11,7.5),sharex=True,layout="constrained",
                      gridspec_kw={"height_ratios":[1,1.2]})
ink="#283640"
support="#00796F"
review="#C38712"
selected=analysis["spectrum"]
energy=np.asarray(selected["energies"])
raw=np.asarray(selected["counts"])
baseline=np.asarray(selected["background"])
net=np.asarray(selected["corrected"])

ax=axes[0]
ax.plot(energy,np.maximum(raw,.8),color=ink,lw=.8,label="Measured counts")
ax.plot(energy,np.maximum(baseline,.8),color=support,lw=1.4,ls="--",label="SNIP background")
ax.set_yscale("log")
ax.set_ylabel("Counts per channel")
ax.set_title("(a) Calibrated spectrum and estimated background",loc="left",fontweight="bold")
ax.legend(loc="upper right",frameon=False)

ax=axes[1]
ax.plot(energy,net,color=ink,lw=.8,zorder=1)
ax.set_yscale("symlog",linthresh=10)
ax.set_ylim(min(-25,float(net.min())*1.2),max(2*float(net.max()),1e5))
ax.set_ylabel("SNIP-corrected counts")
ax.set_xlabel("Energy (keV)")
ax.set_title("(b) Detected spectral features and physical review",loc="left",fontweight="bold",pad=24)
for i,p in enumerate(peaks):
    x=p["energy_keV"]
    compatible=bool(p["automatic_choices"])
    color=support if compatible else review
    is_shoulder=p["origin"]=="shoulder"
    # Stagger feature labels to keep close lines readable.
    level=.96 if i%2==0 else .86
    ax.axvline(x,ymin=.02,ymax=level-.035,color=color,lw=1.05,ls=":" if is_shoulder else "--",alpha=.85,zorder=2)
    ax.text(x,level,p["id"],transform=ax.get_xaxis_transform(),ha="center",
            va="bottom",rotation=90,color=color,weight="semibold",fontsize=8.4,
            bbox=dict(facecolor="white",edgecolor="none",pad=.6,alpha=.92),zorder=4)
    if is_shoulder:
        index=int(np.argmin(abs(energy-x)))
        ax.scatter([x],[net[index]],marker="^",s=34,color=review,edgecolor="white",linewidth=.6,zorder=5)
handles=[Line2D([0],[0],color=support,ls="--",label="Physically compatible"),
         Line2D([0],[0],color=review,ls="--",label="Needs review"),
         Line2D([0],[0],color=review,ls=":",marker="^",label="Shoulder candidate")]
ax.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,-.17),
          ncol=3,frameon=False)
for ax in axes:
    ax.grid(alpha=.16,lw=.5)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlim(1,16)
fig.savefig(args.output/"complete_identification_workflow.png",dpi=350,facecolor="white")
fig.savefig(args.output/"complete_identification_workflow.svg",facecolor="white")
plt.close(fig)
