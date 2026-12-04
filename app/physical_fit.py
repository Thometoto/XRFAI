"""Conservative local Poisson fits for automatic, reversible peak interpretation.

No learned score is used as physical evidence. Automatic means compatible with
this response model, not a calibrated probability or a final scientific label.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, xlogy

from app.lines import LineLibrary


def residual(counts, expected):
    expected = np.maximum(expected, 1e-12)
    deviance = 2*(expected-counts+xlogy(counts,counts/expected))
    return np.sign(counts-expected)*np.sqrt(np.maximum(deviance,0))


def shape(x, step, lines, offset, width):
    sigma = width/2.35482
    return sum(w*(ndtr((x+step/2-e-offset)/sigma)-ndtr((x-step/2-e-offset)/sigma))
               for e,w in lines)


def fit_quality(deviance, background_deviance):
    """Descriptive deviance reduction on the SAME bins, never a probability."""
    if not np.isfinite(deviance) or not np.isfinite(background_deviance) or background_deviance<1e-9:
        return None
    return float(100*np.clip(1-deviance/background_deviance,0,1))


@lru_cache(maxsize=1)
def generator():
    return LineLibrary()


@lru_cache(maxsize=256)
def groups(element, family):
    """Keep resolved Lbeta clusters separate in the fit, grouped in the UI."""
    g = generator()
    # A companion family may be outside the measured/excited catalogue (Mo K).
    if not any(line["element"]==element and line["family"]==family and
               line["production_data_available"] for line in g.catalog_lines):
        return []
    raw = g.get_lines(element,family)
    output = []
    for group in [family+"alpha",family+"beta",family+"gamma"]:
        positions = {line["energy_keV"] for line in g.catalog_lines
                     if line["element"]==element and line["display_name"].startswith(group)}
        transitions = sorted((e,w) for e,w in raw if e in positions)
        clusters = []
        for e,w in transitions:
            if not clusters or e-clusters[-1][-1][0]>.10:
                clusters.append([])
            clusters[-1].append((e,w))
        for cluster in clusters:
            total = sum(w for _,w in cluster)
            lines = [(e,w/total) for e,w in cluster]
            center = sum(e*w for e,w in lines)
            if 1<=center<=16:
                output.append({"name":group,"center":center,"weight":total,"lines":lines})
    return output


def fit_region(energy, counts, components, window, offset_bounds=(-.06,.06),
               width_bounds=(.07,.24), nuisance=(), constant=False, return_curve=False):
    """Independent nonnegative areas + shared shift/width + positive continuum."""
    mask = (energy>=window[0]) & (energy<=window[1])
    x,y = energy[mask],counts[mask]
    n = len(components)
    if len(x)<=n+6:
        return {"valid":False,"reason":"Insufficient measured channels."}
    step = float(energy[1]-energy[0])
    t = (x-x[0])/(x[-1]-x[0])
    fixed = sum((area*shape(x,step,lines,shift,width) for area,lines,shift,width in nuisance),np.zeros(len(x)))
    def predict(p):
        left = p[n+2]; right = left if constant else p[n+3]
        return fixed+left*(1-t)+right*t+sum(p[j]*shape(x,step,lines,p[n],p[n+1]) for j,lines in enumerate(components))
    area = max(float((y-fixed).sum())*.6/max(n,1),1.)
    baseline = max(float(np.percentile(y,10)),.1)
    low = [0.]*n+[offset_bounds[0],width_bounds[0],0.]
    high = [max(float(y.sum())*10,100)]*n+[offset_bounds[1],width_bounds[1],max(float(y.max())*3,100)]
    if not constant:
        low.append(0.); high.append(high[-1])
    trials = []
    for shift in [np.clip(.02,*offset_bounds), np.mean(offset_bounds)]:
        initial = [area]*n+[shift,np.clip(.14,*width_bounds),baseline]
        if not constant:
            initial.append(baseline)
        fit = least_squares(lambda p:residual(y,predict(p)),initial,bounds=(low,high),x_scale="jac",max_nfev=500)
        if fit.success:
            trials.append(fit)
    if not trials:
        return {"valid":False,"reason":"Local fit did not converge."}
    best = min(trials,key=lambda fit:fit.cost)
    p = best.x; expected = predict(p)
    def null(p):
        return fixed+p[0]*(1-t)+(p[0] if constant else p[1])*t
    null_fit = least_squares(lambda p:residual(y,null(p)),[baseline]*(1 if constant else 2),bounds=(0,np.inf),max_nfev=300)
    at_bound = min(p[n]-low[n],high[n]-p[n])<.005 or min(p[n+1]-low[n+1],high[n+1]-p[n+1])<.003
    dof = max(1,len(y)-len(p))
    relative_rms = float(np.sqrt(np.mean((y-expected)**2))/max(float(expected.max()),1))
    deviance = float(2*best.cost)
    improvement = float(2*(null_fit.cost-best.cost))
    compatible = not at_bound and improvement>=15 and (deviance/dof<=2.5 or relative_rms<.03)
    result = {"valid":True,"compatible":bool(compatible),"areas_counts":list(map(float,p[:n])),
            "offset_keV":float(p[n]),"fwhm_keV":float(p[n+1]),"deviance":deviance,
            "deviance_per_dof":deviance/dof,"improvement":improvement,"relative_rms":relative_rms,
            "at_bound":bool(at_bound),"window_keV":[float(x[0]),float(x[-1])],"parameters":len(p),
            "background_deviance":float(2*null_fit.cost),
            "fit_quality_percent":fit_quality(deviance,float(2*null_fit.cost))}
    if return_curve:
        result["curve"] = {"energies":x.tolist(),"counts":y.tolist(),"expected":expected.tolist(),
                           "continuum_and_neighbors":null(p[n+2:]).tolist()}
    return result


def verify_unresolved_k(peak, candidate, energy, counts, nuisance):
    """Compare complete families when alpha/beta cannot form independent peaks."""
    if candidate["family"]!="K" or candidate["line_group"]!="Kalpha":
        return
    principal = groups(candidate["element"],"K")
    alpha = max((g for g in principal if g["name"]=="Kalpha"),key=lambda g:g["weight"],default=None)
    beta = max((g for g in principal if g["name"]=="Kbeta"),key=lambda g:g["weight"],default=None)
    if not alpha or not beta or beta["center"]-alpha["center"]>1.2*candidate.get("fit",{}).get("fwhm_keV",.1):
        return
    window = (max(1.,alpha["center"]-.28),min(16.,beta["center"]+.25))
    def complete(element,family):
        raw = generator().get_lines(element,family)
        total = sum(w for _,w in raw)
        return [(e,w/total) for e,w in raw],total
    lines,_ = complete(candidate["element"],"K")
    fitted = fit_region(energy,counts,[lines],window,nuisance=nuisance)
    alternate = fit_region(energy,counts,[lines],window,nuisance=nuisance,constant=True)
    if not fitted.get("compatible") or not alternate.get("compatible"):
        return
    if abs(fitted["offset_keV"]-alternate["offset_keV"])>.015 or not .6<=fitted["areas_counts"][0]/max(alternate["areas_counts"][0],1e-9)<=1.7:
        return
    ambiguous = False
    comparisons = {}
    alternatives = {(c["element"],c["family"]) for c in peak["candidates"] if c["kind"]=="element" and c["element"]!=candidate["element"]}
    for element,family in alternatives:
        other_lines,total = complete(element,family)
        other = fit_region(energy,counts,[other_lines],window,nuisance=nuisance)
        if not other.get("valid"):
            ambiguous = True;continue
        not_supported = other["deviance"]-fitted["deviance"]>=10 and not other.get("compatible")
        # A dominant L interpretation must also be consistent with detectable K emission.
        # This is a conditional explanation check, not an element-absence declaration.
        remote = {}
        if family=="L":
            kgroups = [g for g in groups(element,"K") if g["name"]=="Kalpha"]
            if kgroups:
                g = max(kgroups,key=lambda g:g["weight"])
                expected = other["areas_counts"][0]*g["weight"]/total
                r = fit_region(energy,counts,[g["lines"]],(g["center"]-.23,g["center"]+.23))
                mask = abs(energy-g["center"])<=.23
                detectable = expected/max(float(np.sqrt(counts[mask].sum())),1)>5 and expected>=50
                remote = {"expected_area_counts":expected,"detectable_under_model":bool(detectable),"fit":r}
                if r.get("valid") and detectable and r["improvement"]<9 and r["areas_counts"][0]<.1*expected:
                    not_supported = True
        comparisons[element] = {"fit":other,"remote_Kalpha":remote,"not_supported_as_main_cause":not_supported}
        if not not_supported and other["deviance"]-fitted["deviance"]<10:
            ambiguous = True
        for c in peak["candidates"]:
            if c.get("element")==element and c["kind"]=="element" and not_supported:
                c["physical_status"]="not_supported"
                c["family_fit"] = other
                c["evidence"]="Not supported as the main cause by the complete family/companion check; traces are not excluded."
    candidate["fit"] = fitted
    candidate["plot_lines"] = lines
    candidate["unresolved_family_comparisons"] = comparisons
    candidate["evidence"]="Complete Kalpha + unresolved Kbeta profile fitted jointly; beta is not required as a separate peak."
    candidate["physical_status"]="inconclusive" if ambiguous else "supported_unresolved"
    for c in peak["candidates"]:
        if c.get("element")==candidate["element"] and c.get("line_group")=="Kbeta":
            c["included_in"] = candidate["key"]


def plot_profile(energy, lines, fit):
    """Sample one fitted component on the visible native-energy grid."""
    centers = [position + fit["offset_keV"] for position, _ in lines]
    margin = 5 * fit["fwhm_keV"] / 2.35482
    start, stop = map(int, np.searchsorted(energy, (min(centers) - margin, max(centers) + margin)))
    if stop <= start:
        return None
    step = float(energy[1] - energy[0])
    component = fit["areas_counts"][0] * shape(
        energy[start:stop], step, lines, fit["offset_keV"], fit["fwhm_keV"]
    )
    return {"start": start, "counts": component.round(3).tolist()}


def verify_peaks(peaks, parents, energy, counts, display_energy=None):
    """Attach diagnostics, then resolve only supported non-competing hypotheses."""
    energy,counts = np.asarray(energy),np.asarray(counts,dtype=float)
    cache = {}
    observed = {}
    for peak in peaks+parents:
        if peak["index"] not in observed:
            center = peak["energy_keV"]
            observed[peak["index"]] = (peak,fit_region(energy,counts,[[(center,1.)]],(center-.18,center+.18),offset_bounds=(-.04,.04)))
    def nuisance(center):
        return [(r["areas_counts"][0],[(p["energy_keV"],1.)],r["offset_keV"],r["fwhm_keV"])
                for p,r in observed.values() if r.get("compatible") and .18<abs(p["energy_keV"]-center)<.65]
    def fitted(element,family,group):
        key = (element,family,group["name"],group["center"])
        if key not in cache:
            lo = min(e for e,_ in group["lines"])-.20
            hi = max(e for e,_ in group["lines"])+.20
            cache[key] = fit_region(energy,counts,[group["lines"]],(max(energy[0],lo),min(energy[-1],hi)),nuisance=nuisance(group["center"]))
        return cache[key]
    def primary(candidate):
        all_groups = groups(candidate["element"],candidate["family"])
        return [max([g for g in all_groups if g["name"]==candidate["family"]+name],key=lambda g:g["weight"],default=None)
                for name in ["alpha","beta"]]
    def supports(candidate, group):
        return [(g,fitted(candidate["element"],candidate["family"],g)) for g in primary(candidate)
                if g and g["name"]!=group["name"] and abs(g["center"]-group["center"])>.18
                and fitted(candidate["element"],candidate["family"],g).get("compatible")]
    def family_supported(candidate, group, r):
        foundation = primary(candidate)
        if not all(foundation) or not r.get("compatible"):
            return False
        a,b = [fitted(candidate["element"],candidate["family"],g) for g in foundation]
        if not a.get("compatible") or not b.get("compatible"):
            return False
        ratio = a["areas_counts"][0]/max(b["areas_counts"][0],1e-9)
        expected = foundation[0]["weight"]/foundation[1]["weight"]
        own_ratio = r["areas_counts"][0]/max(a["areas_counts"][0],1e-9)/(group["weight"]/foundation[0]["weight"])
        return abs(a["offset_keV"]-b["offset_keV"])<=.025 and abs(r["offset_keV"]-a["offset_keV"])<=.03 and .2<=ratio/expected<=5 and .15<=own_ratio<=5
    contexts = {}
    for peak in peaks:
        for c in peak["candidates"]:
            if c["kind"]!="element":
                continue
            matching = [g for g in groups(c["element"],c["family"]) if g["name"]==c["line_group"]]
            if not matching:
                c["physical_status"]="inconclusive";continue
            group = min(matching,key=lambda g:abs(g["center"]-peak["energy_keV"]))
            r = fitted(c["element"],c["family"],group)
            others = supports(c,group)
            contexts[(peak["id"],c["key"])] = (group,others)
            valid = family_supported(c,group,r)
            c["fit"] = r
            c["physical_status"] = "supported_family" if valid else "inconclusive" if r.get("compatible") else "not_supported"
            c["companion_regions_keV"] = [g["center"] for g,_ in others]
            c["evidence"] = ("Principal alpha/beta family fits compatible (positions, widths and broad ratio check)."
                             if valid else "Family not established by the physical fit; absence is not inferred.")
    # Jointly test unresolved pairs only when each has an external principal line.
    joint_support = {}
    for peak in peaks:
        eligible = []
        for c in peak["candidates"]:
            if c["kind"]!="element" or (peak["id"],c["key"]) not in contexts:
                continue
            group,others = contexts[(peak["id"],c["key"])]
            foundation = primary(c)
            if others and any(g and abs(g["center"]-group["center"])<.005 for g in foundation):
                eligible.append((c,group,others))
        accepted_pairs = []
        for (ca,ga,oa),(cb,gb,ob) in combinations(eligible[:8],2):
            if ca["element"]==cb["element"] or abs(ga["center"]-gb["center"])<.08:
                continue
            external = [max(o,key=lambda pair:pair[1]["improvement"])[1] for o in [oa,ob]]
            anchor = float(np.median([r["offset_keV"] for r in external]))
            bounds = (max(-.06,anchor-.015),min(.06,anchor+.015))
            window = (min(e for g in [ga,gb] for e,_ in g["lines"])-.12,
                      max(e for g in [ga,gb] for e,_ in g["lines"])+.18)
            fixed = nuisance(peak["energy_keV"])
            both = fit_region(energy,counts,[ga["lines"],gb["lines"]],window,offset_bounds=bounds,width_bounds=(.09,.23),nuisance=fixed)
            if not both.get("compatible"):
                continue
            singles = [fit_region(energy,counts,[g["lines"]],window,offset_bounds=bounds,width_bounds=(.09,.23),nuisance=fixed) for g in [ga,gb]]
            if any(not r.get("valid") for r in singles) or min(r["deviance"] for r in singles)-both["deviance"]<10:
                continue
            alternate = fit_region(energy,counts,[ga["lines"],gb["lines"]],window,offset_bounds=bounds,width_bounds=(.09,.23),nuisance=fixed,constant=True)
            if not alternate.get("compatible") or any(not .4<=x/max(y,1e-9)<=2.5 for x,y in zip(alternate["areas_counts"],both["areas_counts"])):
                continue
            consistent = True
            for j,(c,g,o) in enumerate([(ca,ga,oa),(cb,gb,ob)]):
                other,r = max(o,key=lambda pair:pair[1]["improvement"])
                ratio = both["areas_counts"][j]/max(r["areas_counts"][0],1e-9)/(g["weight"]/other["weight"])
                consistent &= .2<=ratio<=5 and abs(both["offset_keV"]-r["offset_keV"])<.03
            if consistent:
                accepted_pairs.append((ca,ga,cb,gb,both))
        if len(accepted_pairs)==1:
            ca,ga,cb,gb,both = accepted_pairs[0]
            peak["joint_fit"] = both
            for j,(c,g) in enumerate([(ca,ga),(cb,gb)]):
                result = dict(both,areas_counts=[both["areas_counts"][j]])
                joint_support[(c["element"],c["family"],g["name"],g["center"])] = result
                c["fit"] = result
                c["physical_status"] = "supported_overlap"
                c["evidence"] = "Joint overlap fit needs both contributions; external principal lines corroborate them."
    # Feed validated joint contributions back into family checks, not into training.
    cache.update(joint_support)
    for peak in peaks:
        for c in peak["candidates"]:
            if c["kind"]=="element" and c.get("physical_status")!="supported_overlap" and (peak["id"],c["key"]) in contexts:
                group,_ = contexts[(peak["id"],c["key"])]
                r = fitted(c["element"],c["family"],group)
                if family_supported(c,group,r):
                    c["fit"] = r
                    c["physical_status"]="supported_family"
                    c["evidence"]="Principal family corroborated by physical fits, including a resolved overlap where applicable."
    for peak in peaks:
        for c in peak["candidates"]:
            if c["kind"]=="element" and c.get("physical_status") not in ["supported_family","supported_overlap"]:
                verify_unresolved_k(peak,c,energy,counts,nuisance(peak["energy_keV"]))
    # Fit observed strong parents without assigning them an element first.
    parent_fits = {}
    for parent in parents:
        center = parent["energy_keV"]
        r = fit_region(energy,counts,[[(center,1.)]],(center-.25,center+.25),offset_bounds=(-.04,.04))
        if r.get("compatible"):
            parent_fits[parent["id"]] = r
    pileup_coefficients = []
    for peak in peaks:
        for c in peak["candidates"]:
            if c["kind"] not in ["escape","pileup"]:
                continue
            ids = c["parent_ids"]
            if not all(identifier in parent_fits for identifier in ids):
                c["physical_status"]="inconclusive";continue
            fits = [parent_fits[identifier] for identifier in ids]
            width = fits[0]["fwhm_keV"] if c["kind"]=="escape" else np.sqrt(sum(r["fwhm_keV"]**2 for r in fits))
            r = fit_region(energy,counts,[[(c["energy_keV"],1.)]],(c["energy_keV"]-.24,c["energy_keV"]+.24),
                           offset_bounds=(-.04,.04),width_bounds=(max(.06,width*.75),min(.35,width*1.3)))
            c["fit"]=r;c["physical_status"]="inconclusive"
            if r.get("compatible"):
                area = r["areas_counts"][0]
                if c["kind"]=="escape":
                    fraction = area/fits[0]["areas_counts"][0]
                    c["escape_fraction"] = fraction
                    if .0001<=fraction<=.02:
                        c["physical_status"]="supported_artifact"
                else:
                    denominator = np.prod([p["areas_counts"][0] for p in fits])*(1 if ids[0]==ids[1] else 2)
                    c["pair_coefficient"] = float(area/denominator)
                    pileup_coefficients.append(c)
            c["evidence"] = "Artifact profile fitted; intensity and parent diagnostics are retained for review."
    # At least two sum-peak assignments must support a common pair-rate scale.
    if len(pileup_coefficients)>=2:
        median = float(np.median([c["pair_coefficient"] for c in pileup_coefficients]))
        for c in pileup_coefficients:
            if .25<=c["pair_coefficient"]/max(median,1e-30)<=4:
                c["physical_status"]="supported_artifact"
    # Do not resolve a remote line using a primary region that is itself ambiguous.
    # Take a snapshot so the result does not depend on iteration order.
    competing = {}
    for peak in peaks:
        supported = [c for c in peak["candidates"] if c.get("physical_status") in ["supported_family","supported_artifact","supported_overlap","supported_unresolved"]]
        competing[peak["id"]] = len({(c.get("element"),c["kind"],tuple(c.get("parent_ids",[]))) for c in supported})>1 and not peak.get("joint_fit")
    for peak in peaks:
        for c in peak["candidates"]:
            if c.get("physical_status") not in ["supported_family","supported_overlap"]:
                continue
            for group in primary(c):
                r = fitted(c["element"],c["family"],group)
                center = group["center"]+r.get("offset_keV",0.)
                anchors = [p for p in peaks if abs(p["energy_keV"]-center)<.12]
                if anchors and any(competing[p["id"]] for p in anchors):
                    c["physical_status"]="ambiguous_family"
                    c["evidence"]="Family fit is plausible, but a principal supporting region has competing explanations."
                    break
    for peak in peaks:
        supported = [c for c in peak["candidates"] if c.get("physical_status") in ["supported_family","supported_artifact","supported_overlap","supported_unresolved"]]
        # Multiple different elements or element/artifact alternatives remain ambiguous.
        labels = {(c.get("element"),c["kind"],tuple(c.get("parent_ids",[]))) for c in supported}
        peak["automatic_choices"] = [c["key"] for c in supported] if len(labels)==1 or (peak.get("joint_fit") and all(c.get("physical_status")=="supported_overlap" for c in supported)) else []
        peak["status"] = "compatible" if peak["automatic_choices"] else "ambiguous" if peak["candidates"] else "unassigned"
    display_energy = energy if display_energy is None else np.asarray(display_energy)
    if len(display_energy) >= 2:
        for peak in peaks:
            for candidate in peak["candidates"]:
                fit = candidate.get("fit", {})
                context = contexts.get((peak["id"], candidate["key"]))
                lines = candidate.pop("plot_lines", None)
                if lines is None and context:
                    lines = context[0]["lines"]
                if lines and fit.get("valid") and fit["areas_counts"][0] > 0:
                    candidate["plot_profile"] = plot_profile(display_energy, lines, fit)
    return {"method":"Native-count Poisson multiplets with positive local continua",
            "fitted_regions":len(cache),"parent_fits":parent_fits,
            "limits":"Compatibility rules are provisional, not posterior probabilities. Missing lines do not exclude an element. "
                     "Unresolved competitors, poor fits and unsupported artifacts remain for human review. "
                     "Mo excitation and inter-group ratios are approximate; absorption/efficiency are not calibrated."}
