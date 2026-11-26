"""Evaluate all four saved models on one simulated development benchmark."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument("--cnn-run", type=Path, required=True)
parser.add_argument("--vit-run", type=Path, required=True)
parser.add_argument("--hybrid-run", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
sys.path.insert(0, str(args.project))

from app.identification import load_model
from training.simulator import RealisticGenerator
from training.train_cnn import prepare_dataset, predict_scores, measure

SEED = 25731
SIZE = 1500
torch.set_num_threads(4)
with np.load(args.project/"training/local/backgrounds.npz",allow_pickle=False) as data:
    generator=RealisticGenerator(data["validation"],SEED)
X, labels, mask = prepare_dataset(generator,SIZE)

metrics = []
decisions = {}
for label, identifier in [("Logistic regression","logistic"),("CNN","cnn_experimental"),
                          ("ViT","vit"),("CNN + ViT","cnn_vit")]:
    loaded=load_model(identifier)
    assert loaded["elements"]==generator.elements
    assert np.array_equal(loaded["energy"],generator.energy)
    model=loaded["model"]
    if identifier=="logistic":
        scores=model.predict_proba(X[:,0,:])
        parameters=model.coefficients.size+model.intercepts.size
    else:
        scores=predict_scores(model,X,torch.device("cpu"))
        parameters=sum(parameter.numel() for parameter in model.parameters())
    result=measure(labels,scores,mask,loaded["threshold"])
    metrics.append({"model":label,"parameters":parameters,**result})
    decisions[label]=scores>=loaded["threshold"]
    print(label,result,flush=True)

# Paired, spectrum-level bootstrap: descriptive uncertainty conditional on
# this synthetic benchmark and the fixed trained checkpoints only.
def per_sample_counts(predicted):
    positive=labels.astype(bool)
    return np.stack([(predicted&positive).sum(axis=1),
                     (predicted&~positive).sum(axis=1),
                     (~predicted&positive).sum(axis=1)],axis=1)

def f1(rows):
    tp,fp,fn=rows.T
    return 2*tp/np.maximum(2*tp+fp+fn,1)

rng=np.random.default_rng(56432)
counts={name:per_sample_counts(decisions[name]) for name in decisions}
indices=rng.integers(0,SIZE,size=(2000,SIZE))
vit=f1(counts["ViT"][indices].sum(axis=1))
hybrid=f1(counts["CNN + ViT"][indices].sum(axis=1))
low,high=np.percentile(vit-hybrid,[2.5,97.5])
print("ViT minus hybrid paired bootstrap interval:",float(low),float(high))

cnn_folder=args.cnn_run
cnn_report=json.loads((cnn_folder/"report.json").read_text(encoding="utf-8"))
cnn_history=json.loads((cnn_folder/"history.json").read_text(encoding="utf-8"))
vit_report=json.loads((args.vit_run/"report.json").read_text(encoding="utf-8"))
hybrid_report=json.loads((args.hybrid_run/"report.json").read_text(encoding="utf-8"))

histories={
    "CNN":(cnn_history,"f1_micro_inclusion","f1_macro_inclusion",cnn_report["best_epoch"]),
    "ViT":(vit_report["history"],"f1_micro","f1_macro",vit_report["best_epoch"]),
    "CNN + ViT":(hybrid_report["history"],"f1_micro","f1_macro",hybrid_report["best_epoch"]),
}
summary={"seed":SEED,"spectra":SIZE,"models":metrics,
         "viT_minus_hybrid_full_micro_f1_bootstrap_95_interval":[float(low),float(high)],
         "bootstrap_replicates":2000,"bootstrap_seed":56432,
         "validation_history":{name:{"epochs":len(rows),"best_epoch":best,
             "best_macro_f1_at_0.5":next(row[ma] for row in rows if row["epoch"]==best)}
             for name,(rows,mi,ma,best) in histories.items()},
         "limitation":"Reused development mixtures generated with validation background templates. Bootstrap measures conditional sample variation only, not training-run variance or independent real-sample performance. CNN starts from pretrained weights; logistic used an earlier fixed dataset."}

args.output.mkdir(parents=True,exist_ok=True)
(args.output/"classification_performance.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")

plt.rcParams.update({"font.size":10.5,"axes.labelsize":11,"axes.titlesize":11.5,
                     "legend.fontsize":9.5,"font.family":"DejaVu Sans","svg.fonttype":"none"})
fig,axes=plt.subplots(1,2,figsize=(10.3,4.2),layout="constrained")
colors={"CNN":"#335C81","ViT":"#00796F","CNN + ViT":"#C16A28"}
for ax,metric,title in zip(axes,[1,2],["(a) Validation micro F1","(b) Validation macro F1"]):
    for name,values in histories.items():
        rows,mi,ma,best=values
        key=values[metric]
        epochs=[r["epoch"] for r in rows]
        scores=[r[key] for r in rows]
        ax.plot(epochs,scores,label=name,color=colors[name],linewidth=1.5)
        selected=next(r[key] for r in rows if r["epoch"]==best)
        ax.scatter(best,selected,color=colors[name],edgecolor="white",linewidth=.9,s=54,zorder=5)
    ax.set_title(title,loc="left",fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1 score")
    ax.set_xlim(0,53)
    ax.set_ylim(.50,.90)
    ax.grid(alpha=.20,linewidth=.6)
    ax.spines[["top","right"]].set_visible(False)
axes[1].legend(loc="lower right",frameon=False)
fig.savefig(args.output/"classification_learning_curves.png",dpi=350,facecolor="white")
fig.savefig(args.output/"classification_learning_curves.svg",facecolor="white")
plt.close(fig)
