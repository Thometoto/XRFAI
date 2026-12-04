"""Independent peak screening and provisional K/L / artifact hypotheses."""
from functools import lru_cache
from itertools import combinations_with_replacement
import hashlib
import json

import numpy as np
from scipy.ndimage import convolve1d
from scipy.signal import find_peaks, peak_widths

from app.background import subtract_background
from app.lines import catalogue


@lru_cache(maxsize=1)
def line_catalog():
    names = {"Kalpha1","Kbeta1","Lalpha1","Lbeta1","Lbeta2","Lbeta3","Lbeta4","Lgamma1"}
    return [line for line in catalogue()
            if line["display_name"] in names and line["production_data_available"]]


def line_name(name):
    """User labels are groups, while individual transitions remain in the fit."""
    return name.rstrip("1234").replace("alpha","α").replace("beta","β").replace("gamma","γ")


def screen_peaks(counts, background, energy, sensitivity):
    """Approximate smoothed-noise screening; not a probability or full deblending."""
    step = float(energy[1]-energy[0])
    sigma = max(.020/step, .5)
    offsets = np.arange(-int(4*sigma+.5), int(4*sigma+.5)+1)
    kernel = np.exp(-.5*(offsets/sigma)**2); kernel /= kernel.sum()
    smoothed = convolve1d(counts-background, kernel)
    variance = convolve1d(np.maximum(counts+background,1), kernel**2)
    indices, details = find_peaks(smoothed, distance=max(1,round(.07/step)), prominence=2)
    widths = peak_widths(smoothed, indices, rel_height=.5)[0]*step
    found = []
    for index,prominence,width in zip(indices,details["prominences"],widths):
        noise = np.sqrt(variance[index])
        statistic = float(smoothed[index]/noise)
        if statistic < sensitivity or prominence/noise < max(2.,sensitivity*.6):
            continue
        a,b,c = smoothed[index-1:index+2]
        correction = np.clip(.5*(a-c)/(a-2*b+c),-.5,.5) if a-2*b+c else 0.
        found.append({"energy_keV":float(energy[index]+correction*step),
                      "index":int(index),"height":float(smoothed[index]),
                      "width_keV":float(width),"screening_statistic":statistic})
    return found


def analyze_peaks(counts, energies, minimum=1., maximum=16., method="snip",
                  snip_half_window=.25, arpls_lambda=1e6, sensitivity=5., manual_energies=None):
    if type(sensitivity) not in (int,float) or not np.isfinite(sensitivity) or not 3<=sensitivity<=10:
        raise ValueError("Peak screening must be between 3 and 10.")
    # Background validation also validates the uploaded counts and calibrated grid.
    selected = subtract_background(counts,energies,method,minimum,maximum,snip_half_window,arpls_lambda)
    full = subtract_background(counts,energies,method,max(0.,energies[0]),energies[-1],snip_half_window,arpls_lambda)
    energy = np.asarray(full["energies"]); measured = np.asarray(full["counts"],dtype=float)
    background = np.asarray(full["background"])
    detected = screen_peaks(measured,background,energy,sensitivity)
    visible = [dict(p,id=f"P{i:02d}",origin="automatic") for i,p in enumerate(
        [p for p in detected if minimum<=p["energy_keV"]<=maximum],1)]
    from app.shoulders import detect_shoulders
    shoulder_regions = detect_shoulders(measured,background,energy,detected)
    for i,region in enumerate([r for r in shoulder_regions if minimum<=r["energy_keV"]<=maximum],1):
        region["id"] = f"S{i:02d}"
        region["neighbor_feature_id"] = next((p["id"] for p in visible if p["index"]==region["neighbor_index"]),None)
        visible.append(region)
    manual_energies = [] if manual_energies is None else manual_energies
    if not isinstance(manual_energies,list) or len(manual_energies)>100:
        raise ValueError("At most 100 manually marked features are supported.")
    for i,value in enumerate(manual_energies,1):
        if type(value) not in (int,float) or not np.isfinite(value) or not minimum<=value<=maximum:
            raise ValueError("Manual peaks must be inside the selected range.")
        if any(abs(p["energy_keV"]-value)<.025 for p in visible):
            continue
        index = int(np.argmin(abs(energy-value)))
        visible.append({"id":f"M{i:02d}","origin":"manual","energy_keV":float(energy[index]),
                        "index":index,"height":float(measured[index]-background[index]),
                        "width_keV":None,"screening_statistic":None})
    visible.sort(key=lambda p:p["energy_keV"])
    lines = line_catalog()
    for peak in visible:
        options = {}
        for line in lines:
            difference = peak["energy_keV"]-line["energy_keV"]
            if abs(difference) <= .11:
                group = line["display_name"].rstrip("1234")
                key = f"line:{line['element']}:{group}"
                transition = {"name":line["display_name"],"energy_keV":float(line["energy_keV"])}
                if key not in options:
                    options[key] = {"key":key,"kind":"element","element":line["element"],
                        "line":line_name(group),"label":f"{line['element']} {line_name(group)}",
                        "energy_keV":float(line["energy_keV"]),"difference_eV":round(difference*1000,1),
                        "family":line["family"],"line_group":group,"transitions":[],
                        "evidence":"Energy match only; family not yet corroborated."}
                options[key]["transitions"].append(transition)
                if abs(difference*1000)<abs(options[key]["difference_eV"]):
                    options[key]["energy_keV"] = float(line["energy_keV"])
                    options[key]["difference_eV"] = round(difference*1000,1)
        peak["candidates"] = list(options.values())
    # Look for another line group of the same element/family at a distinct peak.
    for peak in visible:
        for candidate in peak["candidates"]:
            others = [other["id"] for other in visible if other["origin"]!="shoulder" and other["id"]!=peak["id"] and
                      abs(other["energy_keV"]-peak["energy_keV"])>.12 and any(
                          c["element"]==candidate["element"] and c["family"]==candidate["family"] and
                          c["line_group"]!=candidate["line_group"] for c in other["candidates"])]
            candidate["supporting_peaks"] = others
            if others:
                candidate["evidence"] = "Other line-group match: "+", ".join(others)+". Ratios/overlaps not fitted."
        peak["candidates"].sort(key=lambda c:(-bool(c["supporting_peaks"]),abs(c["difference_eV"]),c["label"]))
    strongest = max((p["height"] for p in detected),default=0.)
    parents = [dict(p,id=next((v["id"] for v in visible if v["index"]==p["index"]),f"R{i:02d}"))
               for i,p in enumerate(detected,1) if strongest>0 and p["height"]>=.05*strongest]
    for peak in visible:
        for parent in parents:
            expected = parent["energy_keV"]-1.73998
            if parent["index"]!=peak["index"] and abs(peak["energy_keV"]-expected)<=.11:
                peak["candidates"].append({"key":f"escape:{parent['id']}","kind":"escape",
                    "label":f"Escape of {parent['id']} ({parent['energy_keV']:.3f} keV) − Si Kα",
                    "energy_keV":expected,"parent_ids":[parent["id"]],"evidence":"Strong parent and energy match; escape fraction not fitted."})
        for a,b in combinations_with_replacement(parents,2):
            expected = a["energy_keV"]+b["energy_keV"]
            if abs(peak["energy_keV"]-expected)<=.11:
                peak["candidates"].append({"key":f"pileup:{a['id']}:{b['id']}","kind":"pileup",
                    "label":f"Pile-up {a['id']} + {b['id']} ({expected:.3f} keV)",
                    "energy_keV":expected,"parent_ids":[a["id"],b["id"]],"evidence":"Strong parents and energy sum; counting-rate model not fitted."})
        peak["status"] = "ambiguous" if peak["candidates"] else "unassigned"
        peak["counts_at_peak"] = float(measured[peak["index"]])
        peak["net_counts_at_peak"] = float(measured[peak["index"]]-background[peak["index"]])
    from app.physical_fit import verify_peaks
    physical = verify_peaks([p for p in visible if p["origin"]!="shoulder"],parents,energy,measured,selected["energies"])
    for peak in visible:
        if peak["origin"]=="shoulder":
            peak["automatic_choices"] = []
            peak["status"] = "shoulder_candidate"
            for candidate in peak["candidates"]:
                candidate["physical_status"] = "inconclusive"
                candidate["evidence"] = "Energy coincidence only. Joint descriptive shapes do not assign an element or artifact."
    physical["shoulder_method"] = "Multiscale curvature followed by nested one/two-component shape fits; tentative shoulders never validate other families."
    settings = {"minimum":minimum,"maximum":maximum,"method":method,"snip_half_window":snip_half_window,
                "arpls_lambda":arpls_lambda,"sensitivity":sensitivity,"algorithm":"physical-review-v5-conservative-shoulders"}
    identity = json.dumps({"counts":counts,"energies":energies,"settings":settings},sort_keys=True,separators=(",",":"))
    return {"physical_fit":physical,"peaks":visible,"parents":parents,"spectrum":selected,"settings":settings,
            "review_key":hashlib.sha256(identity.encode()).hexdigest(),
            "notice":"Automatic assignments are compatible with a local physical fit, not certain identifications. "
                     "Only unresolved features need review; every decision can be overridden. Labels group K/L transitions. "
                     "S markers are exploratory shoulders, not independently resolved peaks. Inspect the joint-fit diagnostics before assigning them."}
