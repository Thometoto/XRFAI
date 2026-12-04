"use strict";

// Campaign sessions reuse the existing spectrum editor and analysis functions.
const campaign = {
  active: false, busy: false, switching: false, stop: false,
  samples: [], nextId: 1, current: null, single: null, collective: null, model: "vit", selectedCell: null,
  supervisionError: "",
};
window.campaign = campaign;

const campaignInputs = ["source", "environment", "channel-1", "channel-2", "energy-1", "energy-2",
  "minimum-energy", "maximum-energy", "background-method", "snip-window", "arpls-lambda",
  "linear-threshold", "peak-sensitivity", "score-threshold", "model-choice", "log-scale",
  "show-background", "show-reference-lines"];
const campaignLabels = ["filename", "status", "calibration-status", "identification-status", "review-storage", "error", "background-warning", "peak-summary"];

function captureSpectrum() {
  return {counts, exposureSeconds, calibration, backgroundResult, peakResult, identificationResult, peakDecisions,
    manualPeaks, reviewKey, view, filter, selectedPeak, zoom: {...plot.view},
    inputs: Object.fromEntries(campaignInputs.map(id => [id, byId(id).type === "checkbox" ? byId(id).checked : byId(id).value])),
    labels: Object.fromEntries(campaignLabels.map(id => [id, byId(id).textContent]))};
}

function restoreSpectrum(state) {
  if (!state) { clearSpectrum(); return; }
  revision++;
  ({counts, calibration, backgroundResult, peakResult, identificationResult, peakDecisions,
    manualPeaks, reviewKey, view, filter, selectedPeak} = state);
  exposureSeconds = state.exposureSeconds ?? null;
  picking = null; markingPeak = false;
  calibrating = analyzing = updatingDisplay = false;
  for (const id of campaignInputs) {
    const value = state.inputs[id];
    if (value === undefined) continue;
    if (byId(id).type === "checkbox") byId(id).checked = value;
    else byId(id).value = value;
  }
  for (const id of campaignLabels) byId(id).textContent = state.labels[id] || "";
  for (const id of ["error", "background-warning"]) message(id, state.labels[id]);
  message("pick-status");
  byId("snip-settings").hidden = byId("background-method").value !== "snip";
  byId("arpls-settings").hidden = byId("background-method").value === "snip";
  renderSpectrum();
  if (state.zoom && counts.length) { plot.view = {...state.zoom}; plot.draw(); }
  renderReview();
}

function editorBusy() { return calibrating || analyzing || updatingDisplay || exporting; }
function saveSelected() {
  const sample = campaign.current;
  if (!sample) return;
  const next = captureSpectrum();
  if (sample.state?.peakResult !== next.peakResult || sample.state?.identificationResult !== next.identificationResult) {
    campaign.collective = null;
  }
  sample.state = next;
}

campaign.changed = function () {
  if (campaign.switching || campaign.busy) return;
  if (!campaign.active) { renderCampaign(); return; }
  if (!editorBusy()) saveSelected();
  renderCampaign();
};

function setMode(active) {
  if (campaign.active === active || campaign.busy || editorBusy()) return;
  campaign.switching = true;
  if (active) {
    campaign.single = captureSpectrum();
    campaign.active = true;
    if (campaign.current?.state) restoreSpectrum(campaign.current.state);
    else clearSpectrum();
    byId("model-choice").value = campaign.model;
    if (!campaign.current?.state) byId("score-threshold").value = byId("model-choice").selectedOptions[0].dataset.threshold;
  } else {
    saveSelected(); campaign.active = false;
    restoreSpectrum(campaign.single);
  }
  byId("campaign-panel").hidden = byId("campaign-results").hidden = !active;
  document.querySelector(".toolbar").classList.toggle("campaign-toolbar",active);
  for (const id of ["open-file","identify","save-analysis"]) byId(id).hidden = active;
  for (const id of ["open-folder","open-multiple","new-campaign","analyze-all","export-campaign"]) byId(id).hidden = !active;
  byId("mode-single").setAttribute("aria-pressed", String(!active));
  byId("mode-campaign").setAttribute("aria-pressed", String(active));
  byId("empty").textContent = active ? "Open a folder or select a campaign spectrum" : "Drop a spectrum or saved analysis ZIP here, or browse";
  campaign.switching = false;
  renderCampaign();
}

function setBusy(busy) {
  campaign.busy = busy;
  document.querySelector(".toolbar").inert = busy;
  document.querySelector(".workspace").inert = busy;
  renderCampaign();
}

function sampleName(sample) { return sample.path; }
function sampleAnalyzed(sample) {
  return sample.state?.peakResult && sample.state?.identificationResult?.model === campaign.model;
}

async function selectSample(sample) {
  saveSelected();
  campaign.current = sample;
  campaign.switching = true;
  if (sample.state) restoreSpectrum(sample.state);
  else {
    // New files start with the standard settings, independently of the previous sample.
    for (const [id, value] of Object.entries({source:"Mo", environment:"air", "minimum-energy":"1", "maximum-energy":"16", "peak-sensitivity":"5", "background-method":"snip", "snip-window":"0.25", "arpls-lambda":"1000000", "linear-threshold":"100"})) byId(id).value = value;
    byId("snip-settings").hidden = false; byId("arpls-settings").hidden = true;
    byId("model-choice").value = campaign.model;
    byId("score-threshold").value = byId("model-choice").selectedOptions[0].dataset.threshold;
    await openFile(sample.file);
    if (!counts.length) byId("filename").textContent = sample.file.name;
  }
  saveSelected();
  campaign.switching = false;
}

async function openSample(sample, element = null) {
  if (campaign.busy || editorBusy()) return;
  setBusy(true);
  try {
    await selectSample(sample);
    if (element && peakResult) {
      const matches = peakResult.peaks.filter(p => p.candidates.some(c => c.element === element && !c.included_in));
      const feature = matches.find(p => needsReview(p)) || matches[0];
      if (feature) openReview(feature);
      else { filter = "elements"; renderReview(); }
      document.querySelector(".workspace").scrollIntoView({block:"start"});
    }
  } finally { setBusy(false); }
}

async function readSavedFile(file) {
  const response = await fetch("/api/open-analysis", {method:"POST", headers:{"Content-Type":"application/octet-stream"}, body:file});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Unable to reopen the analysis.");
  return result;
}

function rememberSavedReview(state) {
  if (!state.reviewKey) return;
  try { localStorage.setItem(state.reviewKey, JSON.stringify({decisions:state.peakDecisions,manual_energies:state.manualPeaks})); }
  catch { /* The imported session itself still contains the decisions. */ }
}

function addSavedSession(saved) {
  const state = saved.state;
  rememberSavedReview(state);
  if (state.identificationResult?.model !== campaign.model) {
    state.identificationResult = null;
    state.inputs["model-choice"] = campaign.model;
    state.inputs["score-threshold"] = [...byId("model-choice").options].find(o=>o.value===campaign.model).dataset.threshold;
    state.labels["identification-status"] = "Run Analyze all to update the classifier scores.";
  }
  const file = new File([state.counts.join("\n")],state.labels.filename,{type:"text/plain"});
  campaign.samples.push({id:`S${campaign.nextId++}`,path:saved.path,file,state});
}

function resetCampaign() {
  campaign.current = null; campaign.samples = []; campaign.collective = null;
  campaign.nextId = 1; campaign.selectedCell = null; campaign.supervisionError = "";
  clearSpectrum();
}

async function installSavedCampaign(bundle) {
  if (campaign.samples.length && !confirm("Open this saved campaign instead of the current one? Export the current campaign first if needed.")) return false;
  resetCampaign();
  if ([...byId("model-choice").options].some(o=>o.value===bundle.model)) campaign.model = bundle.model;
  byId("model-choice").value = campaign.model;
  for (const saved of bundle.sessions) addSavedSession(saved);
  await selectSample(campaign.samples[0]);
  await runSupervision();
  byId("campaign-status").textContent = `${campaign.samples.length} measurements imported.${bundle.skipped?.length ? ` ${bundle.skipped.length} measurements had no saved analysis.` : ""}`;
  return true;
}

campaign.openSavedFile = async function(file) {
  if (campaign.busy || editorBusy()) return;
  setBusy(true);
  let bundle;
  try { bundle = await readSavedFile(file); }
  catch (error) { message("error",error.message); }
  finally { setBusy(false); }
  if (!bundle) return;
  if (bundle.kind === "campaign") {
    if (!campaign.active) setMode(true);
    setBusy(true);
    try { await installSavedCampaign(bundle); }
    catch (error) { message("error",error.message); }
    finally { setBusy(false); }
  } else {
    const state = bundle.sessions[0].state;
    rememberSavedReview(state);
    restoreSpectrum(state);
    byId("review-storage").textContent = "Saved analysis reopened.";
  }
};

campaign.importFiles = async function (files) {
  if (!campaign.active || campaign.busy || editorBusy()) return;
  const supported = [...files].filter(file => /\.(txt|csv|tsv|zip|png|json)$/i.test(file.name)).sort((a,b) => (a.webkitRelativePath || a.name).localeCompare(b.webkitRelativePath || b.name));
  if (!supported.length) { byId("campaign-status").textContent = "No supported spectrum files found."; return; }
  saveSelected(); setBusy(true);
  const issues = [];
  try {
    for (const file of supported) {
      const path = file.webkitRelativePath || file.name;
      if (/\.(zip|png|json)$/i.test(file.name)) {
        try {
          const bundle = await readSavedFile(file);
          if (bundle.kind === "campaign") {
            if (supported.length !== 1) throw new Error("Open a saved campaign ZIP separately.");
            await installSavedCampaign(bundle); return;
          }
          if (!campaign.samples.length && bundle.sessions[0].state.identificationResult) campaign.model = bundle.sessions[0].state.identificationResult.model;
          for (const saved of bundle.sessions) addSavedSession(saved);
        } catch(error) { issues.push(`${file.name}: ${error.message}`); }
      } else {
        if (campaign.samples.some(s => s.path === path && s.file.size === file.size && s.file.lastModified === file.lastModified)) continue;
        campaign.samples.push({id:`S${campaign.nextId++}`,path,file,state:null});
      }
    }
    campaign.collective = null;
    if (!campaign.current && campaign.samples.length) await selectSample(campaign.samples[0]);
    if (campaign.samples.length && campaign.samples.every(sampleAnalyzed)) await runSupervision();
    byId("campaign-status").textContent = `${campaign.samples.length} measurements imported.`;
    message("error",issues.join(" "));
  } finally { setBusy(false); }
};

function table(headers) {
  const root = document.createElement("table"), head = root.createTHead().insertRow();
  for (const title of headers) { const cell = document.createElement("th"); cell.textContent = title; head.append(cell); }
  return root;
}
function addCell(row, content) {
  const cell = row.insertCell();
  if (content instanceof Node) cell.append(content); else cell.textContent = content ?? "—";
  return cell;
}
function sampleButton(sample, element = null) {
  const button = document.createElement("button"); button.type = "button";
  button.textContent = sampleName(sample); button.disabled = campaign.busy || editorBusy();
  button.addEventListener("click", () => openSample(sample,element));
  return button;
}
function renderSampleList() {
  const root = table(["Measurement", "Status", "Needs review"]), body = root.createTBody();
  for (const sample of campaign.samples) {
    const row = body.insertRow(); row.classList.toggle("selected", sample === campaign.current);
    addCell(row,sampleButton(sample));
    const state = sample.state;
    addCell(row,sampleAnalyzed(sample) ? "Analyzed" : state?.calibration ? "Calibrated" : state ? "Needs calibration / import" : "Not analyzed");
    const pending = state?.peakResult?.peaks.filter(p => {
      const decision = state.peakDecisions[p.id];
      return decision?.action === "review" || (!decision && !p.automatic_choices.length);
    }).length;
    addCell(row,pending);
  }
  byId("campaign-list").replaceChildren(root);
}

function elementScores(sample) {
  return Object.fromEntries((sample.state?.identificationResult?.results || []).map(r => [r.element,r.score]));
}
function manualElements(sample, elements) {
  const accepted = new Set(), state = sample.state;
  if (!state?.peakResult) return accepted;
  for (const peak of state.peakResult.peaks) {
    const decision = state.peakDecisions[peak.id];
    if (decision?.action !== "accepted") continue;
    for (const candidate of peak.candidates) {
      if (candidate.kind === "element" && decision.selected?.includes(candidate.key) && elements.has(candidate.element)) accepted.add(candidate.element);
    }
    // Free text is not a composition label unless it is exactly an element symbol.
    if (elements.has(decision.custom?.trim())) accepted.add(decision.custom.trim());
  }
  return accepted;
}

function campaignData() {
  const analyzed = campaign.samples.filter(sampleAnalyzed);
  const elements = new Set(analyzed.flatMap(s => Object.keys(elementScores(s))));
  const rows = analyzed.map(sample => ({sample, scores:elementScores(sample), manual:manualElements(sample,elements),
    physics:sample.state.peakResult.element_physics || {}, alerts:campaign.collective?.alerts[sample.id] || []}));
  for (const row of rows) {
    // Manual reviews are shown separately; they never enter the trained supervisor.
    const peers = rows.filter(other => other !== row);
    row.manualPeers = {};
    for (const other of peers) for (const e of other.manual) {
      if (!row.manual.has(e) && row.scores[e] < row.sample.state.identificationResult.threshold) {
        (row.manualPeers[e] ||= []).push(sampleName(other.sample));
      }
    }
  }
  return {rows, elements:[...elements].sort()};
}

function renderOverview() {
  const {rows,elements} = campaignData();
  const visible = elements.filter(e => byId("campaign-all-elements").checked || rows.some(r =>
    r.scores[e] >= r.sample.state.identificationResult.threshold || r.manual.has(e) || r.alerts.some(a => a.element === e) || r.manualPeers[e]));
  const matrix = table(["Element", ...rows.map(r => r.sample.file.name)]), body = matrix.createTBody();
  for (const e of visible) {
    const tr = body.insertRow(); const title = document.createElement("th"); title.textContent = e; tr.append(title);
    for (const row of rows) {
      const score = row.scores[e], manual = row.manual.has(e), alert = row.alerts.find(a => a.element === e), contextual = !!row.manualPeers[e];
      const symbol = alert ? (alert.action.includes("omission") ? " +?" : " −?") : "";
      const button = document.createElement("button"); button.type = "button"; button.className = "heat-cell";
      button.textContent = `${score.toFixed(2)}${manual ? " M" : ""}${symbol}${contextual ? " R" : ""}`;
      button.disabled = campaign.busy || editorBusy();
      button.setAttribute("aria-pressed",String(campaign.selectedCell?.id === row.sample.id && campaign.selectedCell.element === e));
      button.addEventListener("click", () => {campaign.selectedCell = {id:row.sample.id,element:e}; renderOverview();});
      const cell = addCell(tr,button);
      cell.classList.toggle("manual",manual); cell.classList.toggle("alert",!!alert);
      cell.style.backgroundColor = `rgba(0,121,111,${.05 + .85*score})`;
      cell.style.color = score > .72 ? "white" : "#142a2c";
      button.title = `${row.sample.path} · ${e} · ${row.physics[e] || "No match"}${alert ? " · " + alert.action : ""}${manual ? " · User accepted" : ""}${contextual ? " · Accepted by user in " + row.manualPeers[e].join(", ") : ""}`;
    }
  }
  byId("campaign-matrix").replaceChildren(visible.length ? matrix : document.createTextNode("Analyze spectra to see element scores."));
  const detail = byId("campaign-cell-detail"), selected = rows.find(r => r.sample.id === campaign.selectedCell?.id), e = campaign.selectedCell?.element;
  detail.hidden = !selected || !visible.includes(e); detail.replaceChildren();
  if (!detail.hidden) {
    const alert = selected.alerts.find(a=>a.element===e);
    const description = document.createElement("p"), title = document.createElement("strong");
    title.textContent = `${selected.sample.file.name} — ${e}`;
    const info = [`Model score: ${selected.scores[e].toFixed(3)}`,`Physical check: ${selected.physics[e] || "No match"}`];
    if (alert) info.push(`${alert.action} · collective score ${alert.collective_score.toFixed(3)} · ${Math.round(alert.peer_vote*100)}% peer votes`);
    if (selected.manual.has(e)) info.push("User accepted");
    if (selected.manualPeers[e]) info.push(`User accepted in ${selected.manualPeers[e].join(", ")} — not confirmed here`);
    description.append(title,document.createElement("br"),document.createTextNode(info.join(" · ")));
    const inspect = sampleButton(selected.sample,e); inspect.textContent = "Inspect spectrum";
    detail.append(description,inspect);
  }
  const count = rows.reduce((n,r)=>n+r.alerts.length,0);
  const notices = campaign.collective ? [`Collective check: ${count} suggestion${count === 1 ? "" : "s"}. Select a cell for details.`, ...campaign.collective.notices]
    : [campaign.supervisionError || (rows.length >= 2 ? "Analyze all to refresh the collective check." : "At least two analyzed spectra are needed for collective checking.")];
  if (campaign.model === "logistic") notices[0] = "Logistic regression has no learned collective check. Manual evidence remains available.";
  byId("campaign-notice").textContent = notices.join(" ");
}

function renderCampaign() {
  const locked = campaign.busy || editorBusy();
  byId("mode-single").disabled = byId("mode-campaign").disabled = locked;
  if (!campaign.active) return;
  for (const id of ["open-folder","open-multiple"]) byId(id).disabled = locked;
  byId("new-campaign").disabled = locked || !campaign.samples.length;
  byId("analyze-all").disabled = locked || !campaign.samples.length;
  byId("export-campaign").disabled = locked || !campaign.samples.some(s => s.state?.peakResult);
  renderSampleList(); renderOverview();
}

async function analyzeAll() {
  if (campaign.busy || editorBusy()) return;
  const planned = campaign.samples.filter(s => !sampleAnalyzed(s));
  campaign.stop = false; setBusy(true); byId("stop-batch").hidden = false;
  const previous = campaign.current;
  let completed = 0;
  try {
    for (const sample of planned) {
      if (campaign.stop) break;
      byId("campaign-status").textContent = `Analyzing ${completed+1}/${planned.length}: ${sampleName(sample)}`;
      await selectSample(sample);
      if (calibration) await runIdentification();
      saveSelected(); completed++; renderCampaign();
    }
    await runSupervision();
  } finally {
    if (previous) await selectSample(previous);
    byId("stop-batch").hidden = true; setBusy(false);
    const remaining = campaign.samples.filter(s => !sampleAnalyzed(s)).length;
    byId("campaign-status").textContent = `${campaign.samples.length-remaining}/${campaign.samples.length} analyzed.${remaining ? ` ${remaining} still need analysis or calibration.` : ""}`;
  }
}

async function runSupervision() {
  campaign.collective = null; campaign.supervisionError = "";
  const analyzed = campaign.samples.filter(sampleAnalyzed);
  if (campaign.model === "logistic" || analyzed.length < 2) return;
  byId("campaign-status").textContent = "Checking the campaign…";
  try {
    const samples = analyzed.map(s => {
      const scores = elementScores(s), states = s.state.peakResult.element_physics;
      if (!states) throw new Error("Reanalyze the spectrum to obtain physical evidence states.");
      return {id:s.id, group:"Campaign", scores, physics:Object.fromEntries(Object.keys(scores).map(e => [e,states[e] || "No match"]))};
    });
    campaign.collective = await processingRequest("/api/campaign", {model:campaign.model,samples});
  } catch (error) { campaign.supervisionError = error.message; }
}

// A small uncompressed ZIP writer: the individual analysis archives are already compressed.
async function campaignZip(files) {
  const chunks = [], central = [], encoder = new TextEncoder(); let offset = 0, centralSize = 0;
  for (const file of files) {
    const name = encoder.encode(file.name), bytes = new Uint8Array(await file.blob.arrayBuffer());
    let crc = -1;
    for (const b of bytes) { crc ^= b; for (let i=0;i<8;i++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0); }
    const local = new Uint8Array(30+name.length), l = new DataView(local.buffer);
    l.setUint32(0,0x04034b50,true); l.setUint16(4,20,true); l.setUint16(6,0x800,true);
    l.setUint32(14,(crc ^ -1) >>> 0,true); l.setUint32(18,bytes.length,true); l.setUint32(22,bytes.length,true); l.setUint16(26,name.length,true); local.set(name,30);
    const directory = new Uint8Array(46+name.length), d = new DataView(directory.buffer);
    d.setUint32(0,0x02014b50,true); d.setUint16(4,20,true); d.setUint16(6,20,true); d.setUint16(8,0x800,true);
    d.setUint32(16,(crc ^ -1) >>> 0,true); d.setUint32(20,bytes.length,true); d.setUint32(24,bytes.length,true); d.setUint16(28,name.length,true); d.setUint32(42,offset,true); directory.set(name,46);
    chunks.push(local,bytes); offset += local.length+bytes.length; central.push(directory); centralSize += directory.length;
  }
  const end = new Uint8Array(22), e = new DataView(end.buffer);
  e.setUint32(0,0x06054b50,true); e.setUint16(8,files.length,true); e.setUint16(10,files.length,true);
  e.setUint32(12,centralSize,true); e.setUint32(16,offset,true);
  return new Blob([...chunks,...central,end], {type:"application/zip"});
}

async function exportCampaign() {
  saveSelected(); setBusy(true);
  const original = campaign.current, files = [], issues = [];
  try {
    const {rows} = campaignData();
    const summary = {format:"xrfai-campaign-v1", exported_at:new Date().toISOString(), model:campaign.model, collective:campaign.collective,
      samples:campaign.samples.map(s => { const row = rows.find(r => r.sample === s); return {id:s.id,file:s.path,analyzed:!!sampleAnalyzed(s),scores:row?.scores,physical_states:row?.physics,manual_elements:row ? [...row.manual] : [],manual_peer_evidence:row?.manualPeers}; })};
    for (const sample of campaign.samples.filter(s => s.state?.peakResult)) {
      let initial = null;
      try {
        byId("campaign-status").textContent = `Exporting ${sampleName(sample)}…`;
        await selectSample(sample);
        initial = captureSpectrum();
        view = "corrected"; renderSpectrum();
        const {blob} = await buildAnalysisArchive(initial);
        const name = sample.file.name.replace(/\.[^.]+$/, "").replace(/[^\w.\-]/g,"_");
        const archive = `${sample.id}_${name}_analysis.zip`;
        files.push({name:archive,blob});
        summary.samples.find(s=>s.id===sample.id).archive = archive;
      } catch (error) { issues.push({file:sample.path,error:error.message}); }
      finally { if (initial) { restoreSpectrum(initial); saveSelected(); } }
    }
    summary.export_errors = issues;
    files.unshift({name:"campaign_summary.json",blob:new Blob([JSON.stringify(summary,null,2)],{type:"application/json"})});
    const lines = ["XRFAI — MEASUREMENT CAMPAIGN", `Model: ${summary.model}`, `Exported: ${summary.exported_at}`,
      "Alerts are review suggestions, not confirmed element assignments.", "", "MEASUREMENTS"];
    for (const s of summary.samples) {
      lines.push(`${s.id}: ${s.file} | ${s.analyzed ? "Analyzed" : "Not fully analyzed"}`,
        `  User accepted: ${s.manual_elements.join(", ") || "None"}`);
      for (const a of summary.collective?.alerts[s.id] || []) lines.push(`  ${a.element}: ${a.action} | model ${a.score.toFixed(3)} | ${a.physical} | collective ${a.collective_score.toFixed(3)}`);
      for (const [element, peers] of Object.entries(s.manual_peer_evidence || {})) lines.push(`  ${element}: user accepted in ${peers.join(", ")} — inspect, not confirmed here`);
    }
    lines.push("", "NOTES", ...(summary.collective?.notices || ["Collective supervision not run."]), ...issues.map(i=>`Export error for ${i.file}: ${i.error}`));
    files.unshift({name:"campaign_summary.txt",blob:new Blob([lines.join("\n")],{type:"text/plain;charset=utf-8"})});
    const url = URL.createObjectURL(await campaignZip(files)), link = document.createElement("a");
    link.href = url; link.download = "XRFAI_campaign.zip"; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
    byId("campaign-status").textContent = issues.length ? `Campaign exported with ${issues.length} export error(s). See the summary.` : "Campaign exported: reopenable analyses and collective summary.";
  } catch (error) { byId("campaign-status").textContent = `Campaign export failed: ${error.message}`; }
  finally { if (original) await selectSample(original); setBusy(false); }
}

byId("mode-single").addEventListener("click", () => setMode(false));
byId("mode-campaign").addEventListener("click", () => setMode(true));
byId("open-folder").addEventListener("click", () => byId("campaign-folder").click());
byId("open-multiple").addEventListener("click", () => byId("campaign-files").click());
byId("new-campaign").addEventListener("click", () => {
  if (campaign.busy || editorBusy()) return;
  if (!confirm("Start a new campaign? Export the current campaign first if you want to keep the analyses and collective results.")) return;
  resetCampaign();
  byId("campaign-status").textContent = "No measurements imported."; renderCampaign();
});
for (const id of ["campaign-folder","campaign-files"]) byId(id).addEventListener("change", event => {campaign.importFiles(event.target.files); event.target.value = "";});
byId("model-choice").addEventListener("change", () => {
  if (!campaign.active) return;
  campaign.model = byId("model-choice").value; campaign.collective = null;
  for (const s of campaign.samples) if (s.state) {
    s.state.identificationResult = null; s.state.inputs["model-choice"] = campaign.model;
    s.state.inputs["score-threshold"] = byId("model-choice").selectedOptions[0].dataset.threshold;
    s.state.labels["identification-status"] = "Model changed · run Analyze to update scores.";
  }
  saveSelected(); renderCampaign();
});
byId("analyze-all").addEventListener("click", analyzeAll);
byId("stop-batch").addEventListener("click", () => {campaign.stop = true; byId("campaign-status").textContent = "Stopping after current spectrum…";});
byId("campaign-all-elements").addEventListener("change", renderOverview);
byId("export-campaign").addEventListener("click", exportCampaign);
