"""Exploratory multiscale shoulders, distinct from independently detected maxima.

No atomic energies are used to locate these regions. Shape fits cannot establish
element identity, particularly on non-Gaussian detector tails.
"""
import numpy as np
from scipy.ndimage import convolve1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from app.physical_fit import residual, shape, fit_quality


def shoulder_candidates(counts, background, energy, maxima):
    if not maxima:
        return []
    step = float(energy[1]-energy[0])
    net = counts-background
    seeds = []
    for scale in [.020,.025,.030,.035,.040,.050]:
        sigma = max(scale/step,.5)
        z = np.arange(-round(4*sigma),round(4*sigma)+1)
        kernel = np.exp(-.5*(z/sigma)**2); kernel /= kernel.sum()
        curvature = (1-(z/sigma)**2)*kernel; curvature -= curvature.mean()
        variance = np.maximum(counts+background,1)
        statistic = convolve1d(net,curvature)/np.sqrt(convolve1d(variance,curvature**2))
        smoothed = convolve1d(net,kernel)
        height_statistic = smoothed/np.sqrt(convolve1d(variance,kernel**2))
        indices,_ = find_peaks(statistic,distance=max(1,round(.05/step)),height=1.)
        for index in indices:
            parent = min(maxima,key=lambda p:abs(p["energy_keV"]-energy[index]))
            distance = abs(parent["energy_keV"]-energy[index])
            ratio = smoothed[index]/max(parent["height"],1e-12)
            if (.12<distance<.65 and parent["screening_statistic"]>=10 and
                    height_statistic[index]>=4 and .0001<ratio<.65 and
                    (distance<=.4 or ratio<=.01)):
                seeds.append({"energy":float(energy[index]),"scale":scale,
                              "curvature_statistic":float(statistic[index]),"height":float(smoothed[index])})
    clusters = []
    for seed in sorted(seeds,key=lambda s:s["energy"]):
        if not clusters or seed["energy"]-clusters[-1][-1]["energy"]>.045:
            clusters.append([])
        clusters[-1].append(seed)
    candidates = []
    for cluster in clusters:
        scales = sorted(set(s["scale"] for s in cluster))
        if len(scales)<3:
            continue
        # One vote per scale avoids duplicate fine-scale extrema shifting the marker.
        votes = [max((s for s in cluster if s["scale"]==scale),key=lambda s:s["curvature_statistic"]) for scale in scales]
        center = float(np.median([s["energy"] for s in votes[:3]]))
        index = int(np.argmin(abs(energy-center)))
        parent = min(maxima,key=lambda p:abs(p["energy_keV"]-center))
        candidates.append({"energy_keV":float(energy[index]),"index":index,"neighbor_index":parent["index"],
                           "neighbor_energy_keV":parent["energy_keV"],"scales_keV":scales,
                           "location_range_keV":[min(s["energy"] for s in cluster),max(s["energy"] for s in cluster)],
                           "curvature_statistic":max(s["curvature_statistic"] for s in cluster),
                           "height":float(np.median([s["height"] for s in votes])),
                           "screening_statistic":None,"width_keV":None,"origin":"shoulder"})
    return candidates


def fit_shouldered_region(energy, counts, shoulder, neighbor, degree=1):
    """Nested one/two Gaussian shapes with free centers and positive continuum."""
    centers = [neighbor["energy_keV"],shoulder["energy_keV"]]
    window = (max(energy[0],min(centers)-.16),min(energy[-1],max(centers)+.20))
    mask = (energy>=window[0])&(energy<=window[1])
    x,y = energy[mask],counts[mask]
    if len(x)<20:
        return {"valid":False,"reason":"Insufficient channels for a joint shape fit."},None
    step = float(energy[1]-energy[0]); t = (x-x[0])/(x[-1]-x[0])
    basis = np.column_stack([1-t,t]) if degree==1 else np.column_stack([(1-t)**2,2*t*(1-t),t*t])
    def fit(number):
        def predict(p):
            return basis@p[3*number:]+sum(p[j]*shape(x,step,[(p[number+j],1.)],0.,p[2*number+j]) for j in range(number))
        lower = [0.]*number+[center-.055 for center in centers[:number]]+[.07]*number+[0.]*basis.shape[1]
        upper = [max(float(y.sum())*5,100)]*number+[center+.055 for center in centers[:number]]+[.30]+([.22] if number==2 else [])+[max(float(y.max())*3,100)]*basis.shape[1]
        trials = []
        for width in [.12,.18]:
            initial = [max(neighbor["height"]*.15/step,1)]
            if number==2:
                initial.append(max(shoulder["height"]*.12/step,1))
            initial += centers[:number]+[width]*number+[max(float(np.percentile(y,10)),.1)]*basis.shape[1]
            trial = least_squares(lambda p:residual(y,predict(p)),initial,bounds=(lower,upper),x_scale="jac",max_nfev=1200)
            if trial.success:
                trials.append(trial)
        if number==2:
            # Preserve nesting: the two-component model can recover the one-peak fit.
            initial = [one.x[0],0.,one.x[1],centers[1],one.x[2],.14,*one.x[3:]]
            trial = least_squares(lambda p:residual(y,predict(p)),initial,bounds=(lower,upper),x_scale="jac",max_nfev=1200)
            if trial.success:
                trials.append(trial)
        if not trials:
            return None,None,None
        best = min(trials,key=lambda trial:trial.cost)
        return best,predict(best.x),(lower,upper)
    one,one_curve,_ = fit(1)
    if one is None:
        return {"valid":False,"reason":"One-component optimization did not converge."},None
    two,two_curve,bounds = fit(2)
    if one is None or two is None:
        return {"valid":False,"reason":"Joint shape optimization did not converge."},None
    improvement = float(2*(one.cost-two.cost))
    at_bound = any(min(two.x[j]-bounds[0][j],bounds[1][j]-two.x[j])<.003 for j in range(2,6))
    report = {"valid":True,"window_keV":list(window),"continuum_degree":degree,
              "one_component_deviance":float(2*one.cost),"two_component_deviance":float(2*two.cost),
              "deviance_improvement":improvement,"extra_parameters":3,
              "AIC_improvement":improvement-6,"deviance_per_dof":float(2*two.cost/(len(x)-len(two.x))),
              "BIC_improvement":improvement-3*np.log(len(x)),
              "component_areas_counts":list(map(float,two.x[:2])),"component_centers_keV":list(map(float,two.x[2:4])),
              "component_FWHM_keV":list(map(float,two.x[4:6])),"parameters_at_bound":bool(at_bound),
              "shape_improvement_percent":fit_quality(float(2*two.cost),float(2*one.cost)),
              "interpretation":"Descriptive shape comparison only; not an elemental or artifact assignment."}
    return report,np.column_stack([x,y,one_curve,two_curve])


def detect_shoulders(counts, background, energy, maxima):
    output = []
    for candidate in shoulder_candidates(counts,background,energy,maxima):
        neighbor = next(p for p in maxima if p["index"]==candidate["neighbor_index"])
        primary,curves = fit_shouldered_region(energy,counts,candidate,neighbor)
        alternate,_ = fit_shouldered_region(energy,counts,candidate,neighbor,degree=2)
        candidate["shoulder_fit"] = primary
        candidate["shoulder_fit_sensitivity"] = alternate
        # Curvature only proposes a region. Keep it only if both local continuum
        # models favor a stable second component after penalizing extra parameters.
        stable = bool(primary.get("valid") and alternate.get("valid") and
                not primary["parameters_at_bound"] and not alternate["parameters_at_bound"] and
                abs(primary["component_centers_keV"][1]-alternate["component_centers_keV"][1])<.04)
        if stable and primary["BIC_improvement"]>0 and alternate["BIC_improvement"]>0:
            candidate["separation_stable"] = True
            candidate["morphology_energy_keV"] = candidate["energy_keV"]
            if candidate["separation_stable"]:
                center = primary["component_centers_keV"][1]
                candidate["index"] = int(np.argmin(abs(energy-center)))
                candidate["energy_keV"] = float(energy[candidate["index"]])
            baseline = np.interp(curves[:,0],energy,background)
            candidate["shoulder_fit_curves"] = {"energies":curves[:,0].tolist(),
                "corrected":(curves[:,1]-baseline).tolist(),
                "one_component":(curves[:,2]-baseline).tolist(),
                "two_components":(curves[:,3]-baseline).tolist()}
            output.append(candidate)
    return output
