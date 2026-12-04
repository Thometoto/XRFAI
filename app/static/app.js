"use strict";

const byId = id => document.getElementById(id);
const plot = new SpectrumPlot("plot", "plot-area", "tooltip", "log-scale");
const viewButtons = [...document.querySelectorAll("[data-view]")];
const filterButtons = [...document.querySelectorAll("[data-filter]")];
let counts = [], exposureSeconds = null, calibration = null, backgroundResult = null;
let peakResult = null, identificationResult = null;
let peakDecisions = {}, manualPeaks = [], reviewKey = null;
let shoulderPreviewPlots = [];
let revision = 0, calibrating = false, analyzing = false, updatingDisplay = false, exporting = false;
let view = "channels", filter = "pending", selectedPeak = null, picking = null, markingPeak = false;

function numericInput(id) {
  const value = byId(id).value.trim();
  return value === "" ? null : Number(value);
}

function scoreThreshold() {
  const threshold = numericInput("score-threshold");
  return threshold !== null && threshold >= 0 && threshold <= 1 ? threshold : identificationResult?.threshold;
}

function message(id, value = "") {
  const element = byId(id);
  element.textContent = value;
  element.hidden = !value;
}

async function processingRequest(route, payload) {
  const response = await fetch(route, {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Processing failed.");
  return result;
}

function syncControls() {
  const hasData = Boolean(counts.length);
  const canCalibrate = hasData && !calibrating;
  for (const id of ["auto-calibrate", "manual-calibrate", "pick-1", "pick-2"]) byId(id).disabled = !canCalibrate;
  byId("clear").disabled = !hasData && byId("filename").textContent === "No spectrum open";
  byId("identify").disabled = !calibration || analyzing || updatingDisplay || Boolean(picking);
  byId("update-display").disabled = !calibration || updatingDisplay;
  byId("mark-peak").disabled = !peakResult || analyzing || Boolean(picking);
  byId("mark-peak").setAttribute("aria-pressed", String(markingPeak));
  byId("save-analysis").disabled = !peakResult || analyzing || exporting;
  byId("reset-view").disabled = !hasData;
  byId("line-control").hidden = !identificationResult || view === "channels";
  byId("overlay-control").hidden = view !== "corrected" || !(backgroundResult || peakResult);
  for (const button of viewButtons) {
    button.disabled = button.dataset.view === "channels" ? !hasData : !calibration;
    button.setAttribute("aria-pressed", String(button.dataset.view === view));
  }
  plot.canvas.style.cursor = picking || markingPeak ? "crosshair" : "default";
  window.campaign?.changed();
}

function resetReview() {
  peakResult = identificationResult = null;
  peakDecisions = {}; manualPeaks = []; reviewKey = null;
  selectedPeak = null; markingPeak = false;
  byId("review-storage").textContent = "";
  byId("pending-count").textContent = "";
  byId("peak-summary").textContent = "Run the analysis to review peaks and shoulders.";
  renderReview();
}

function renderSpectrum({keepZoom = false} = {}) {
  byId("empty").hidden = Boolean(counts.length);
  const legend = byId("element-legend");
  legend.hidden = true;
  if (!counts.length) { plot.clear(); syncControls(); return; }
  const previous = {start: plot.start, step: plot.step, size: plot.counts.length, view: plot.view};
  const isRaw = view === "channels" || !calibration;
  const showElements = !isRaw && view === "corrected" && filter === "elements" && peakResult;
  const correction = view === "corrected"
    ? (showElements ? peakResult.spectrum : backgroundResult || peakResult?.spectrum) : null;
  let energies = isRaw ? null : calibration.energies;
  let curves = [{label: "Measured counts", counts, color: "#182222"}];
  if (correction) {
    energies = correction.energies;
    curves = [{label: "Background-subtracted counts", counts: correction.corrected, color: "#182222"}];
    if (byId("show-background").checked) {
      curves.push({label: "Measured counts", counts: correction.counts, color: "#4158a0"},
        {label: "Estimated background", counts: correction.background, color: "#a85e13"});
    }
  }
  if (showElements && correction) {
    const components = elementCurves(correction);
    curves.push(...components);
    legend.hidden = !components.length;
    legend.replaceChildren(...(components.length ? curves : []).map(curve => {
      const key = document.createElement("span");
      key.style.setProperty("--curve-color", curve.color);
      key.textContent = curve.label;
      return key;
    }));
  }
  const threshold = Math.max(0.1, numericInput("linear-threshold") || 100);
  plot.label = isRaw ? "Channel" : "Energy (keV)";
  plot.markers = [];
  plot.setCurves(curves, energies, correction ? threshold : null);
  if (keepZoom && previous.size === plot.counts.length && previous.start === plot.start && previous.step === plot.step) {
    plot.view = previous.view;
  }
  byId("plot-title").textContent = !legend.hidden ? "Fitted element contributions" : correction
    ? `${backgroundResult?.method === "arpls" ? "arPLS" : "SNIP"}-corrected spectrum`
    : isRaw ? "Raw spectrum" : "Calibrated spectrum";
  renderPeakMarkers();
  syncControls();
}

function rangePayload() {
  return {counts, energies: calibration.energies, minimum: numericInput("minimum-energy"),
    maximum: numericInput("maximum-energy")};
}

async function changeView(next) {
  if (next !== "channels") picking = null;
  if (next === "channels") markingPeak = false;
  message("pick-status");
  if (next === "corrected" && !backgroundResult && !peakResult && calibration) {
    await updateBackground();
    return;
  }
  view = next;
  renderSpectrum();
}

function clearSpectrum() {
  revision++;
  counts = []; exposureSeconds = null; calibration = null; backgroundResult = null;
  calibrating = analyzing = updatingDisplay = false;
  picking = null; view = "channels"; filter = "pending";
  byId("file").value = "";
  byId("filename").textContent = "No spectrum open";
  byId("status").textContent = "";
  byId("calibration-status").textContent = "Not calibrated";
  byId("identification-status").textContent = "Open a measurement to begin.";
  byId("channel-1").value = byId("channel-2").value = "";
  byId("energy-1").value = "2.95770";
  byId("energy-2").value = byId("source").value === "Mo" ? "17.47934" : "8.04778";
  message("pick-status"); message("error"); message("background-warning");
  resetReview();
  renderSpectrum();
}

async function openFile(file) {
  if (!file) return;
  if (/\.(zip|png|json)$/i.test(file.name)) {
    await window.campaign.openSavedFile(file);
    return;
  }
  clearSpectrum();
  const version = revision;
  byId("filename").textContent = file.name;
  byId("status").textContent = "Opening…";
  syncControls();
  try {
    if (file.size > 8 * 1024 * 1024) throw new Error("Choose a file up to 8 MB.");
    const response = await fetch("/api/spectrum", {
      method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Unable to read this spectrum.");
    if (version !== revision) return;
    counts = data.counts;
    exposureSeconds = data.exposure_seconds ?? null;
    byId("status").textContent = `${counts.length.toLocaleString("en-US")} channels`;
    await runCalibration("automatic");
  } catch (error) {
    if (version !== revision) return;
    clearSpectrum();
    message("error", error.message);
  }
}

async function runCalibration(mode) {
  if (!counts.length) return;
  const version = ++revision;
  calibrating = true; analyzing = updatingDisplay = false;
  calibration = null; backgroundResult = null; view = "channels"; picking = null;
  resetReview();
  message("error"); message("pick-status"); message("background-warning");
  byId("calibration-status").textContent = "Calibrating…";
  byId("identification-status").textContent = "Finding calibration references…";
  renderSpectrum();
  const payload = {counts, mode, source: byId("source").value, environment: byId("environment").value};
  if (mode === "manual") {
    payload.references = [1, 2].map(index => ({
      channel: numericInput(`channel-${index}`), energy: numericInput(`energy-${index}`),
    }));
  }
  try {
    const result = await processingRequest("/api/calibrate", payload);
    if (version !== revision) return;
    calibration = result;
    result.references.forEach((ref, index) => {
      byId(`channel-${index + 1}`).value = ref.channel.toFixed(3);
      byId(`energy-${index + 1}`).value = ref.energy;
    });
    byId("calibration-status").textContent = mode === "automatic" ?
      `Calibrated · Ar/${payload.source}` : "Calibrated · manual";
    byId("identification-status").textContent = "Ready to analyze.";
    view = "measured";
  } catch (error) {
    if (version !== revision) return;
    message("error", error.message);
    byId("calibration-status").textContent = "Calibration needs review";
    byId("identification-status").textContent = "Set two known references in Manual calibration.";
    byId("settings").open = byId("manual-calibration").open = true;
  } finally {
    if (version === revision) { calibrating = false; renderSpectrum(); }
  }
}

async function updateBackground() {
  if (!calibration || updatingDisplay) return;
  const version = revision;
  updatingDisplay = true;
  syncControls();
  message("error"); message("background-warning");
  byId("identification-status").textContent = "Estimating displayed background…";
  try {
    const result = await processingRequest("/api/background", {
      ...rangePayload(), method: byId("background-method").value,
      snip_half_window: numericInput("snip-window"), arpls_lambda: numericInput("arpls-lambda"),
    });
    if (version !== revision) return;
    backgroundResult = result;
    message("background-warning", result.warnings.join(" "));
    byId("identification-status").textContent = `${result.minimum_keV}–${result.maximum_keV} keV · display background`;
    view = "corrected";
  } catch (error) {
    if (version === revision) { message("error", error.message); byId("identification-status").textContent = "Background display needs review."; }
  } finally {
    if (version === revision) { updatingDisplay = false; renderSpectrum(); }
  }
}

async function loadPeaks(version, restore = false) {
  const payload = {...rangePayload(), source: byId("source").value,
    method: "snip", snip_half_window: 0.25, sensitivity: numericInput("peak-sensitivity"),
    manual_energies: manualPeaks};
  let result = await processingRequest("/api/peaks", payload);
  if (version !== revision) return;
  const key = `xrfai-review-v1:${result.review_key}`;
  if (restore && key !== reviewKey) {
    reviewKey = key;
    let saved;
    try { saved = JSON.parse(localStorage.getItem(key) || "null"); }
    catch { byId("review-storage").textContent = "Local review unavailable."; }
    peakDecisions = saved?.decisions || {};
    const savedEnergies = saved?.manual_energies;
    if (Array.isArray(savedEnergies) && savedEnergies.length <= 100 &&
        savedEnergies.every(e => Number.isFinite(e) && e >= payload.minimum && e <= payload.maximum)) {
      if (savedEnergies.length) {
        result = await processingRequest("/api/peaks", {...payload, manual_energies: savedEnergies});
        if (version !== revision) return;
      }
      manualPeaks = savedEnergies;
    }
  }
  peakResult = result;
}

async function runIdentification() {
  if (!calibration || analyzing) return;
  const version = ++revision;
  analyzing = true; updatingDisplay = false;
  backgroundResult = null; filter = "pending";
  resetReview(); syncControls();
  message("error"); message("background-warning");
  byId("identification-status").textContent = "Analyzing spectrum…";
  try {
    await loadPeaks(version, true);
    if (version !== revision) return;
    view = "corrected";
    renderSpectrum(); renderReview();
    identificationResult = await processingRequest("/api/identify", {
      counts, energies: calibration.energies, model: byId("model-choice").value,
      source: byId("source").value, environment: byId("environment").value,
    }).then(result => version === revision ? result : null);
    if (version !== revision) return;
    byId("identification-status").textContent = "Analysis complete · select a feature to inspect it.";
    renderReview(); renderPeakMarkers();
  } catch (error) {
    if (version !== revision) return;
    message("error", error.message);
    byId("identification-status").textContent = peakResult ? "Physical review available · model failed." : "Analysis needs review.";
  } finally {
    if (version === revision) { analyzing = false; renderReview(); syncControls(); }
  }
}

function appendScoreRow(body,row,lines = null,physical = null) {
  const tr = document.createElement("tr");
  const values = [row.element,row.score.toFixed(3)];
  if (lines !== null) values.push(lines || "—");
  if (physical !== null) values.push(physical);
  for (const value of values) {
    const td = document.createElement("td");
    td.textContent = value;
    tr.appendChild(td);
  }
  if (lines !== null) tr.children[2].className = "reference-lines";
  body.appendChild(tr);
}

function physicalEvidence(element) {
  if (!peakResult) return "—";
  let possible = false;
  for (const peak of peakResult.peaks) {
    for (const candidate of peak.candidates) {
      if (candidate.kind !== "element" || candidate.element !== element) continue;
      if (peak.automatic_choices.includes(candidate.key)) return `Compatible fit (${peak.id})`;
      if (!peak.automatic_choices.length && candidate.physical_status !== "not_supported") possible = true;
    }
  }
  return possible ? "Needs peak review" : "No automatic assignment";
}

function renderCandidates() {
  if (!identificationResult) return;
  renderPeakMarkers();
  const threshold = scoreThreshold();
  const candidates = identificationResult.results.filter(row => row.score >= threshold);
  const names = new Set(candidates.map(row => row.element));
  const lines = identificationResult.reference_lines.filter(line => names.has(line.element));
  byId("candidate-rows").textContent = "";
  for (const row of candidates) {
    const referenceText = lines.filter(line => line.element === row.element)
      .map(line => `${line.line} ${line.energy_keV.toFixed(3)}`).join(" · ");
    appendScoreRow(byId("candidate-rows"),row,referenceText,physicalEvidence(row.element));
  }
  byId("candidate-summary").textContent = candidates.length ?
    `${candidates.length} candidate element(s) at score ≥ ${threshold}.` : "No element above this threshold.";
}

function reviewState(peak) {
  const decision = Object.hasOwn(peakDecisions,peak.id) ? peakDecisions[peak.id] : null;
  return decision && ["accepted","ignored","review"].includes(decision.action) ? decision : null;
}

function automaticChoices(peak) {
  return !reviewState(peak) ? (peak.automatic_choices || []) : [];
}
function retainedCandidates(peak) {
  const decision = reviewState(peak);
  const keys = decision?.action === "accepted" ? (decision.selected || []) : automaticChoices(peak);
  return peak.candidates.filter(c => !c.included_in && keys.includes(c.key));
}

function elementCurves(spectrum, overBackground = false) {
  const palette = ["#2563eb", "#ad1183", "#00856e", "#d26707", "#6d4cc5",
    "#b92837", "#087988", "#856010", "#cc3e80", "#3b7810"];
  const components = new Map(), seen = new Set();
  for (const peak of peakResult?.peaks || []) {
    for (const candidate of retainedCandidates(peak)) {
      const profile = candidate.plot_profile;
      if (candidate.kind !== "element" || !profile?.counts?.some(value => value > 0)) continue;
      const key = candidate.key + "@" + profile.start;
      if (seen.has(key)) continue;
      seen.add(key);
      if (!components.has(candidate.element)) {
        components.set(candidate.element, Array(spectrum.energies.length).fill(null));
      }
      const values = components.get(candidate.element);
      for (let i = 0; i < profile.counts.length; i++) {
        const bin = profile.start + i;
        if (profile.counts[i] > 0 && bin >= 0 && bin < values.length) {
          values[bin] = (values[bin] || 0) + profile.counts[i];
        }
      }
    }
  }
  return [...components].sort(([a], [b]) => a.localeCompare(b)).map(([label, values], index) => ({
    label,
    counts: overBackground ? values.map((value, i) => value === null ? null : value + spectrum.background[i]) : values,
    color: palette[index] || "hsl(" + (index * 137.508 % 360) + " 65% 37%)", lineWidth: 2,
  }));
}

function needsReview(peak) {
  const decision = reviewState(peak);
  return decision?.action === "review" || (!decision && !automaticChoices(peak).length);
}
function reviewText(peak) {
  const decision = reviewState(peak);
  if (decision?.action === "ignored") return "Ignored by user";
  if (decision?.action === "accepted") {
    const chosen = peak.candidates.filter(c => decision.selected?.includes(c.key)).map(c => c.label);
    if (decision.custom) chosen.push(decision.custom);
    return `User: ${chosen.join(" + ")}`;
  }
  const automatic = automaticChoices(peak);
  if (automatic.length) return `Physical fit compatible: ${peak.candidates.filter(c => automatic.includes(c.key)).map(c => c.label).join(" + ")}`;
  if (peak.origin === "shoulder") return peak.separation_stable ? "Shoulder — attribution needs review" : "Shoulder — separation uncertain";

  if (peak.candidates.length === 0) return "No matching line or artifact";

  const plausible = peak.candidates.filter(
    candidate => !candidate.included_in && candidate.physical_status !== "not_supported"
  );

  if (plausible.length === 0) return "No hypothesis supported by the fit";

  const names = [...new Set(
    plausible.map(candidate => candidate.element || candidate.label)
  )];

  if (names.length > 1) {
    const extra = names.length > 3 ? ` + ${names.length - 3} more` : "";
    return `Competing hypotheses: ${names.slice(0, 3).join(" / ")}${extra}`;
  }

  return `${names[0]} — evidence inconclusive`;
}

function updatePeakSummary() {
  if (!peakResult) return;
  const pending = peakResult.peaks.filter(needsReview).length;
  byId("pending-count").textContent = pending;
  const unknown = peakResult.peaks.filter(p => needsReview(p) && !p.candidates.length).length;
  const ignored = peakResult.peaks.filter(p => reviewState(p)?.action === "ignored").length;
  const reviewed = peakResult.peaks.filter(p => reviewState(p)?.action === "accepted").length;
  const shoulders = peakResult.peaks.filter(p => p.origin === "shoulder").length;
  byId("peak-summary").textContent = `${peakResult.peaks.length} features · ${shoulders} ${shoulders === 1 ? "shoulder" : "shoulders"} · ${pending} to review${unknown ? ` (${unknown} without proposals)` : ""} · ${reviewed} reviewed · ${ignored} ignored`;
}

function persistReview() {
  if (!peakResult || !reviewKey) return;
  try {
    localStorage.setItem(reviewKey,JSON.stringify({decisions:peakDecisions,manual_energies:manualPeaks}));
    byId("review-storage").textContent = "Decisions saved in this browser. Export to keep a separate copy.";
  } catch { byId("review-storage").textContent = "Browser storage unavailable. Export to keep your decisions."; }
  window.campaign?.changed();
}

function formatFitQuality(value) { return value > 99.9 && value < 100 ? ">99.9%" : `${value.toFixed(1)}%`; }

function peakQualityText(peak) {
  const d = reviewState(peak);
  const keys = d?.action === "accepted" ? d.selected : automaticChoices(peak);
  const scores = peak.candidates.filter(c => keys?.includes(c.key)).map(c => (c.family_fit || c.fit)?.fit_quality_percent).filter(Number.isFinite);
  if (!scores.length) return "—";
  const low = Math.min(...scores), high = Math.max(...scores);
  return Math.abs(high-low)<0.1 ? formatFitQuality(low) : `${low.toFixed(1)}–${high.toFixed(1)}%`;
}

function addShoulderPreview(container,peak) {
  const fit = peak.shoulder_fit;
  if (!fit?.valid || !peak.shoulder_fit_curves) return;
  const details = document.createElement("details"), summary = document.createElement("summary");
  summary.textContent = `Joint shape fit with ${peak.neighbor_feature_id || "neighboring feature"}`;
  details.appendChild(summary);
  const explanation = document.createElement("p"); explanation.className = "help";
  explanation.textContent = `${peak.separation_stable ? "The two-shape description is stable in the tested background variants." : "The separation is unstable or not established; a detector tail or background structure can mimic a second component."} Fitted centers: ${fit.component_centers_keV.map(e => e.toFixed(4)).join(" / ")} keV. Deviance improvement: ${fit.deviance_improvement.toFixed(1)} for 3 extra parameters. This does not identify elements.`;
  details.appendChild(explanation);
  const prefix = `preview-${peak.id}`;
  const area = document.createElement("div"); area.id = `${prefix}-area`; area.className = "plot-area"; area.style.height = "260px";
  const canvas = document.createElement("canvas"); canvas.id = `${prefix}-canvas`; canvas.setAttribute("aria-label",`Joint shape fit for ${peak.id}`);
  const tooltip = document.createElement("div"); tooltip.id = `${prefix}-tooltip`; tooltip.className = "plot-tooltip"; tooltip.hidden = true;
  area.append(canvas,tooltip); details.appendChild(area);
  const label = document.createElement("label"); label.className = "checkbox";
  const log = document.createElement("input"); log.type = "checkbox"; log.checked = true; log.id = `${prefix}-log`;
  label.append(log,document.createTextNode(" Signed logarithmic view")); details.appendChild(label);
  const legend = document.createElement("p"); legend.className = "help";
  legend.textContent = "Green: SNIP-corrected measurement · Blue: one component · Orange: two components. Both fitted curves have the same SNIP baseline removed for display.";
  details.appendChild(legend);
  const reset = document.createElement("button"); reset.type = "button"; reset.textContent = "Reset local zoom"; details.appendChild(reset);
  let plot = null;
  reset.addEventListener("click",() => plot?.resetZoom());
  details.addEventListener("toggle",() => {
    if (!details.open) return;
    if (!plot) {
      plot = new SpectrumPlot(canvas.id,area.id,tooltip.id,log.id,"Energy (keV)");
      shoulderPreviewPlots.push(plot);
      const data = peak.shoulder_fit_curves;
      plot.setCurves([{label:"SNIP-corrected measurement",counts:data.corrected,color:"#059669"},
        {label:"One component",counts:data.one_component,color:"#2563eb"},
        {label:"Two components",counts:data.two_components,color:"#ea580c"}],data.energies,100);
    } else plot.draw();
  });
  container.appendChild(details);
}

function addChoices(details, peak) {
  const decision = reviewState(peak);
  const fieldset = document.createElement("fieldset"), legend = document.createElement("legend");
  legend.textContent = "Possible interpretations"; fieldset.appendChild(legend);
  const rejected = document.createElement("details"), rejectedTitle = document.createElement("summary");
  rejectedTitle.textContent = "Unsupported matches"; rejected.appendChild(rejectedTitle);
  for (const candidate of peak.candidates) {
    if (candidate.included_in) continue;
    const label = document.createElement("label"), checkbox = document.createElement("input"), text = document.createElement("span");
    checkbox.type = "checkbox"; checkbox.value = candidate.key;
    checkbox.checked = !!decision?.selected?.includes(candidate.key) || automaticChoices(peak).includes(candidate.key);
    const score = identificationResult?.results.find(r => r.element === candidate.element)?.score;
    const position = candidate.transitions?.length > 1 ? `${Math.min(...candidate.transitions.map(t => t.energy_keV)).toFixed(3)}–${Math.max(...candidate.transitions.map(t => t.energy_keV)).toFixed(3)}` : candidate.energy_keV.toFixed(3);
    const displayedFit = candidate.family_fit || candidate.fit;
    const quality = displayedFit?.fit_quality_percent;
    text.textContent = `${candidate.label} · ${position} keV`;
    if (Number.isFinite(quality)) {
      text.textContent += ` · fit ${formatFitQuality(quality)}`;
    }

    const companions = candidate.companion_regions_keV || [];
    text.title = [
      score !== undefined ? `Model score ${score.toFixed(3)}` : "",
      candidate.evidence,
      companions.length
        ? `Companion regions: ${companions.map(e => e.toFixed(3)).join(", ")} keV`
        : "",
      ...(candidate.transitions || []).map(t => `${t.name}: ${t.energy_keV.toFixed(4)} keV`),
    ].filter(Boolean).join("\n");
    label.append(checkbox,text);
    if (candidate.physical_status === "not_supported") rejected.appendChild(label);
    else fieldset.appendChild(label);
  }
  if (rejected.children.length>1) fieldset.appendChild(rejected);
  details.appendChild(fieldset);
  const customLabel = document.createElement("label"), custom = document.createElement("input");
  customLabel.className = "field"; customLabel.textContent = "Your interpretation";
  custom.type = "text"; custom.maxLength = 200; custom.value = decision?.custom || "";
  customLabel.appendChild(custom); details.appendChild(customLabel);
  const message = document.createElement("p"); message.className = "help"; message.setAttribute("role","status");
  const actions = document.createElement("div"); actions.className = "detail-actions";
  for (const [title,action] of [["Apply interpretation","accepted"],["Ignore feature","ignored"],["Reopen review",null],...(peak.automatic_choices?.length ? [["Use automatic result","automatic"]] : [])]) {
    const button = document.createElement("button"); button.type = "button"; button.textContent = title;
    button.addEventListener("click",() => {
      const selected = [...fieldset.querySelectorAll("input:checked")].map(input => input.value);
      if (action === "accepted" && !selected.length && !custom.value.trim()) {
        message.textContent = "Select a proposal or enter your interpretation."; return;
      }
      if (action === "automatic") delete peakDecisions[peak.id];
      else if (action) peakDecisions[peak.id] = {action,selected,custom:custom.value.trim(),updated_at:new Date().toISOString()};
      else peakDecisions[peak.id] = {action:"review",selected:[],custom:"",updated_at:new Date().toISOString()};
      persistReview(); renderReview(); renderPeakMarkers();
    });
    actions.appendChild(button);
  }
  details.append(actions, message);
}

function analysisReport() {
  return {format:"xrfai-peak-review-v1",filename:byId("filename").textContent,
    exported_at:new Date().toISOString(),review_key:peakResult.review_key,settings:peakResult.settings,
    source:byId("source").value,environment:byId("environment").value,
    exposure_seconds:exposureSeconds,
    calibration:{mode:calibration.mode,gain:calibration.gain,offset:calibration.offset,references:calibration.references},
    background_step3:backgroundResult ? {method:backgroundResult.method,parameters:backgroundResult.parameters,converged:backgroundResult.converged,warnings:backgroundResult.warnings} : null,
    model:identificationResult ? {name:identificationResult.model,threshold:scoreThreshold(),scores:identificationResult.results,preprocessing:identificationResult.preprocessing,checkpoint:identificationResult.checkpoint} : null,
    peaks:peakResult.peaks.map(p => ({...p,user_decision:reviewState(p),display_status:reviewText(p),display_quality:peakQualityText(p)})),parents:peakResult.parents,
    notice:peakResult.notice,physical_fit:peakResult.physical_fit};
}

function renderReview() {
  const root = byId("peak-review"), list = byId("peak-list"), detail = byId("peak-detail");
  const listPosition = list.scrollTop;
  for (const preview of shoulderPreviewPlots) preview.destroy();
  shoulderPreviewPlots = [];
  list.replaceChildren(); detail.replaceChildren(); detail.hidden = true;
  root.hidden = filter === "elements" || !peakResult;
  byId("identification-results").hidden = filter !== "elements" || !identificationResult;
  for (const button of filterButtons) button.setAttribute("aria-pressed", String(button.dataset.filter === filter));
  updatePeakSummary();
  if (filter === "elements") {
    if (!identificationResult) return;
    byId("all-score-rows").replaceChildren();
    for (const row of identificationResult.results) appendScoreRow(byId("all-score-rows"), row);
    renderCandidates();
    return;
  }
  if (!peakResult) return;
  const available = peakResult.peaks.filter(peak => filter === "all" || needsReview(peak));
  const current = available.find(peak => peak.id === selectedPeak);
  for (const peak of available) {
    const button = document.createElement("button"); button.type = "button";
    button.className = "feature-row";
    button.setAttribute("aria-pressed", String(peak === current));
    const id = document.createElement("span"); id.className = "feature-id"; id.textContent = peak.id;
    const energy = document.createElement("span"); energy.textContent = `${peak.energy_keV.toFixed(3)} keV`;
    const shape = document.createElement("small");
    shape.textContent = peak.origin === "shoulder" ? "Shoulder" : peak.origin === "manual" ? "Manual" : "Peak";
    const status = document.createElement("small"); status.textContent = reviewText(peak);
    if (needsReview(peak)) status.className = "peak-pending";
    button.append(id, energy, shape, status);
    button.addEventListener("click", () => openReview(peak));
    list.appendChild(button);
  }
  list.scrollTop = listPosition;
  if (!available.length) list.textContent = filter === "pending" ? "No features need review." : "No features were marked.";
  if (!current) return;
  detail.hidden = false;
  const title = document.createElement("h3"); title.tabIndex = -1;
  title.textContent = `${current.id} · ${current.energy_keV.toFixed(4)} keV`;
  const info = document.createElement("p"); info.className = "help";
  info.textContent = `${Math.round(current.net_counts_at_peak).toLocaleString("en-US")} net counts`;
  detail.append(title, info);
  if (current.origin === "shoulder") addShoulderPreview(detail, current);
  addChoices(detail, current);
}

function openReview(peak) {
  const leavingElements = filter === "elements";
  if (filter === "elements" || (filter === "pending" && !needsReview(peak))) filter = "all";
  selectedPeak = peak.id;
  if (leavingElements) renderSpectrum({keepZoom: true});
  renderReview(); renderPeakMarkers();
  byId("peak-list").querySelector("[aria-pressed=true]")?.scrollIntoView({block: "nearest"});
  byId("peak-detail").querySelector("h3")?.focus({preventScroll: true});
  byId("peak-detail").scrollIntoView({block: "nearest"});
}

function featureMarkers(start, step) {
  return (peakResult?.peaks || []).flatMap((peak, index) => {
    const decision = reviewState(peak);
    const retained = decision?.action === "accepted" || automaticChoices(peak).length > 0;
    const labels = retainedCandidates(peak).map(candidate =>
      candidate.kind === "element" ? candidate.label : candidate.kind === "escape" ? "Escape" : "Pile-up");
    const name = retained ? [...new Set(labels)].join(" + ") || decision?.custom || peak.id : peak.id;
    return [{
      channel: (peak.energy_keV - start) / step,
      label: peak.id === selectedPeak ? name + " ▸" : name,
      row: index % 3,
      color: retained ? "#00796f" : decision?.action === "ignored" ? "#64748b" :
        peak.origin === "shoulder" ? "#7c3aed" : "#b96a06",
    }];
  });
}

function renderPeakMarkers() {
  if (filter === "elements") {
   plot.markers = [];
    plot.hideHover();
    return;
  }
  plot.markers = view === "channels" ? [] : featureMarkers(plot.start, plot.step);
  if (view !== "channels" && identificationResult && byId("show-reference-lines").checked) {
    const threshold = scoreThreshold();
    const names = new Set(identificationResult.results.filter(row => row.score >= threshold).map(row => row.element));
    plot.markers.push(...identificationResult.reference_lines.filter(line => names.has(line.element)).map((line, index) => ({
      channel: (line.energy_keV - plot.start) / plot.step,
      label: `${line.element} ${line.line}`, row: 3 + index % 2, color: "#6474dc",
    })));
  }
  if (view === "channels" && calibration) {
    plot.markers.push(...calibration.references.map((ref, index) => ({
      channel: ref.channel, label: ref.label || `Reference ${index + 1}`, color: "#00796f",
    })));
  }
  plot.hideHover();
}

plot.onPick = async channel => {
  if (picking) {
    byId(`channel-${picking}`).value = channel;
    picking = null;
    message("pick-status", "Channel selected. Enter its reference energy, then apply manual calibration.");
    syncControls();
    return;
  }
  if (view === "channels" || !peakResult) return;
  const energy = plot.start + channel * plot.step;
  if (markingPeak) {
    const version = ++revision;
    analyzing = true; markingPeak = false;
    manualPeaks = [...manualPeaks, energy];
    message("pick-status"); message("error"); syncControls();
    try {
      await loadPeaks(version);
      if (version !== revision) return;
      persistReview(); renderSpectrum({keepZoom: true});
      const added = peakResult.peaks.find(peak => peak.origin === "manual" && Math.abs(peak.energy_keV - energy) <= plot.step * 1.5);
      if (added) openReview(added);
    } catch (error) {
      if (version !== revision) return;
      manualPeaks.pop(); message("error", error.message);
    } finally {
      if (version === revision) { analyzing = false; renderReview(); syncControls(); }
    }
    return;
  }
  const tolerance = 10 * plot.step * (plot.view.right - plot.view.left) / (plot.geometry.box.right - plot.geometry.box.left);
  let nearest = null, distance = tolerance;
  for (const peak of peakResult.peaks) {
    const gap = Math.abs(peak.energy_keV - energy);
    if (gap < distance) { nearest = peak; distance = gap; }
  }
  if (nearest) openReview(nearest);
};

for (const id of ["open-file", "empty"]) byId(id).addEventListener("click", () => {
  if (window.campaign?.active) byId("campaign-folder").click();
  else byId("file").click();
});
byId("file").addEventListener("change", event => {openFile(event.target.files[0]); event.target.value = "";});
for (const name of ["dragover", "dragleave", "drop"]) {
  plot.area.addEventListener(name, event => {
    event.preventDefault();
    plot.area.classList.toggle("dragover", name === "dragover");
    if (name === "drop") {
      if (window.campaign?.active) window.campaign.importFiles(event.dataTransfer.files);
      else openFile(event.dataTransfer.files[0]);
    }
  });
}
for (const button of viewButtons) button.addEventListener("click", () => changeView(button.dataset.view));
for (const button of filterButtons) button.addEventListener("click", async () => {
  const leavingElements = filter === "elements";
  filter = button.dataset.filter;
  if (filter === "elements" && peakResult) {
    if (view === "corrected") renderSpectrum({keepZoom: true});
    else await changeView("corrected");
  } else if (leavingElements) {
    renderSpectrum({keepZoom: true});
  }
  renderReview();
});
for (const index of [1, 2]) byId(`pick-${index}`).addEventListener("click", () => {
  picking = index; markingPeak = false; view = "channels";
  message("pick-status", `Click the raw spectrum to set channel ${index}.`);
  renderSpectrum(); plot.area.scrollIntoView({block: "center"});
});
byId("auto-calibrate").addEventListener("click", () => runCalibration("automatic"));
byId("manual-calibrate").addEventListener("click", () => runCalibration("manual"));
byId("source").addEventListener("change", () => runCalibration("automatic"));
byId("clear").addEventListener("click", clearSpectrum);
byId("identify").addEventListener("click", runIdentification);
byId("update-display").addEventListener("click", updateBackground);
byId("reset-view").addEventListener("click", () => plot.resetZoom());
byId("show-background").addEventListener("change", () => renderSpectrum({keepZoom: true}));
byId("show-reference-lines").addEventListener("change", renderPeakMarkers);
byId("linear-threshold").addEventListener("change", () => renderSpectrum({keepZoom: true}));
byId("score-threshold").addEventListener("change", () => {
  const input = byId("score-threshold");
  const value = numericInput("score-threshold");
  if (value === null || !Number.isFinite(value) || value < 0 || value > 1) {
    input.value = identificationResult?.threshold ?? byId("model-choice").selectedOptions[0].dataset.threshold;
  }
  if (filter === "elements") renderCandidates();
  else renderPeakMarkers();
  window.campaign?.changed();
});
for (const id of ["minimum-energy", "maximum-energy", "peak-sensitivity"]) {
  byId(id).addEventListener("change", () => {
    if (!calibration) return;
    revision++;
    analyzing = updatingDisplay = false;
    backgroundResult = null;
    resetReview();
    view = "measured";
    byId("identification-status").textContent = "Analysis settings changed · run Analyze to update.";
    message("error"); message("background-warning");
    renderSpectrum();
  });
}
byId("background-method").addEventListener("change", () => {
  const snip = byId("background-method").value === "snip";
  byId("snip-settings").hidden = !snip;
  byId("arpls-settings").hidden = snip;
});
byId("model-choice").addEventListener("change", event => {
  if (analyzing) { revision++; analyzing = updatingDisplay = false; }
  identificationResult = null;
  byId("score-threshold").value = event.target.selectedOptions[0].dataset.threshold;
  if (calibration) byId("identification-status").textContent = "Model changed · run Analyze to update scores.";
  renderReview(); renderPeakMarkers(); syncControls();
});
byId("mark-peak").addEventListener("click", () => {
  markingPeak = !markingPeak;
  if (markingPeak && view === "channels") { view = "corrected"; renderSpectrum(); }
  message("pick-status", markingPeak ? "Click the spectrum at the feature you want to mark." : "");
  syncControls();
});

syncControls();

async function buildAnalysisArchive(session = captureSpectrum()) {
    const report = analysisReport();
    const spectrum = peakResult.spectrum;
    const energies = spectrum.energies;
    const start = energies[0], step = energies[1] - start;
    const curves = [
      {label: "Measured counts", counts: spectrum.counts, color: "#182222"},
      {label: "Estimated background", counts: spectrum.background, color: "#a84a1a"},
      ...elementCurves(spectrum, true),
    ];
    report.spectrum = spectrum;
    report.plot_view = {axis: "keV", view: "measured", minimum: start, maximum: energies.at(-1),
      logarithmic: plot.log.checked, linear_threshold_counts: null};

    const width = 1200, plotWidth = 980, heading = 46, ratio = 2, rowHeight = 21;
    const legendHeight = 32 + curves.length * rowHeight + (curves.length > 2 ? 26 : 0);
    const graphHeight = Math.max(580, legendHeight + 40);
    const height = heading + graphHeight + 14;
    const image = document.createElement("canvas");
    image.width = width * ratio; image.height = height * ratio;
    const ctx = image.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.fillStyle = "white"; ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#13233d"; ctx.font = "20px sans-serif";
    ctx.fillText(report.filename, 62, 33, width - 80);
    ctx.save(); ctx.translate(0, heading);
    drawSpectrum(ctx, plotWidth, graphHeight, {curves, start, step, label: "Energy (keV)",
      view: {left: 0, right: energies.length - 1}, logarithmic: plot.log.checked, linearThreshold: null,
      markers: []});
    ctx.restore();

    const legendX = plotWidth + 14, legendY = heading + 18;
    ctx.fillStyle = "#f4f7f6";
    ctx.fillRect(legendX, legendY, width - legendX - 18, legendHeight);
    const textX = legendX + 12;
    ctx.textAlign = "left"; ctx.fillStyle = "#13233d"; ctx.font = "bold 13px sans-serif";
    ctx.fillText("Spectrum", textX, legendY + 19);
    let y = legendY + 39;
    for (const [i, curve] of curves.entries()) {
      if (i === 2) {
        ctx.fillStyle = "#13233d"; ctx.font = "bold 13px sans-serif";
        ctx.fillText("Elements", textX, y + 3);
        y += 24;
      }
      ctx.fillStyle = curve.color; ctx.fillRect(textX, y - 5, 19, 3);
      ctx.fillStyle = "#13233d"; ctx.font = "12px sans-serif";
      ctx.fillText(curve.label, textX + 27, y);
      y += rowHeight;
    }
    byId("review-storage").textContent = "Preparing analysis download…";
    const response = await fetch("/api/export",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({report,session,image_png:image.toDataURL("image/png")})});
    if (!response.ok) {
      const error = await response.json(); throw new Error(error.error || "Unable to save the analysis.");
    }
    return {blob: await response.blob(), filename: report.filename};
}

byId("save-analysis").addEventListener("click",async () => {
  if (!peakResult) return;
  const version = revision;
  exporting = true; syncControls();
  try {
    const {blob,filename} = await buildAnalysisArchive();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url;
    a.download = `${filename.replace(/\.[^.]+$/, "").replace(/[<>:"/\\|?*\x00-\x1f]/g,"_")}_analysis.zip`;
    a.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
    if (version === revision) byId("review-storage").textContent = "Download prepared: report, graph and reopenable analysis.";
  } catch(error) { if (version === revision) byId("review-storage").textContent = error.message; }
  finally { exporting = false; syncControls(); }
});
