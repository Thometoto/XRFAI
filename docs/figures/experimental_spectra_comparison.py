"""Compare the four classifiers on the seven development reference samples."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--references", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
args=parser.parse_args()
sys.path.insert(0,str(args.project))

from app.calibration import automatic_calibration
from app.identification import prepare_spectrum, load_model
from app.spectrum import read_raw_spectrum
from training.train_cnn import predict_scores

torch.set_num_threads(4)
references=json.loads((args.references).read_text(encoding="utf-8"))
models={name:load_model(identifier) for name,identifier in [
    ("Logistic regression","logistic"),("CNN","cnn_experimental"),
    ("ViT","vit"),("CNN + ViT","cnn_vit"),
]}
totals={name:{"listed":0,"unlisted":0,"reference":0} for name in models}
report=[]
for reference in references:
    sample=reference["sample"]
    raw=(args.data/f"{sample}-15mn.txt").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==reference["sha256"]
    counts=read_raw_spectrum(raw)
    calibration=automatic_calibration(counts,"Mo")
    energy=calibration["offset"]+calibration["gain"]*np.arange(len(counts))
    row={"sample":sample,"models":{}}
    print(sample,flush=True)
    for name,loaded in models.items():
        prepared=prepare_spectrum(counts,energy,loaded["energy"],loaded["preprocessing"])
        if name=="Logistic regression":
            scores=loaded["model"].predict_proba(prepared)[0]
        else:
            scores=predict_scores(loaded["model"],prepared,torch.device("cpu"))[0]
        listed=(set(reference["listed_elements"])|{"Fe"})&set(loaded["elements"])
        declared={e for e,s in zip(loaded["elements"],scores) if s>=loaded["threshold"]}
        hits=declared&listed
        unlisted=declared-listed
        row["models"][name]={"threshold":loaded["threshold"],"reference":sorted(listed),
                              "listed_hits":sorted(hits),"unlisted":sorted(unlisted),
                              "not_proposed":sorted(listed-hits),
                              "scores":{e:float(s) for e,s in zip(loaded["elements"],scores)}}
        totals[name]["listed"]+=len(hits)
        totals[name]["unlisted"]+=len(unlisted)
        totals[name]["reference"]+=len(listed)
        print(f"  {name:20s} {len(hits)}/{len(listed)} listed, {len(unlisted)} unlisted: {', '.join(sorted(declared))}")
    report.append(row)
print("Totals:",totals)
args.output.mkdir(parents=True,exist_ok=True)
(args.output/"experimental_spectra_comparison.json").write_text(json.dumps({
    "samples":report,"totals":totals,
    "limitation":"Classifier proposals only. Reference sets are photographed label entries plus Fe, restricted to the 87 model classes. Unlisted elements are unknown, not confirmed absent. Listed elements are not necessarily detectable. These specimens informed the generator and are not independent external validation.",
},indent=2),encoding="utf-8")
