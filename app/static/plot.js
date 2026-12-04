"use strict";

// One shared plot for raw channels and calibrated energies. No scientific processing here.
class SpectrumPlot {
  constructor(canvasId, areaId, tooltipId, logId, label = "Channel") {
    this.canvas = document.getElementById(canvasId);
    this.area = document.getElementById(areaId);
    this.tooltip = document.getElementById(tooltipId);
    this.log = document.getElementById(logId);
    this.context = this.canvas.getContext("2d");
    this.label = label;
    this.counts = [];
    this.curves = [];
    this.linearThreshold = null;
    this.start = 0;
    this.step = 1;
    this.markers = [];
    this.onPick = null;
    this.dragging = null;
    this.log.addEventListener("change", () => this.hideHover());
    this.canvas.addEventListener("wheel", event => this.zoom(event), {passive: false});
    this.canvas.addEventListener("pointerdown", event => {
      if (!this.geometry || event.button !== 0) return;
      this.dragging = {x: this.position(event).x, left: this.view.left,
                       span: this.view.right-this.view.left, moved: false};
      this.canvas.setPointerCapture(event.pointerId);
    });
    this.canvas.addEventListener("pointermove", event => this.pointerMove(event));
    this.canvas.addEventListener("pointerup", event => {
      const click = this.dragging && !this.dragging.moved;
      this.dragging = null;
      if (click && this.onPick && this.inside(this.position(event))) {
        this.onPick(this.channelAt(this.position(event).x));
      }
    });
    for (const name of ["pointercancel", "lostpointercapture"]) {
      this.canvas.addEventListener(name, () => { this.dragging = null; });
    }
    this.canvas.addEventListener("pointerleave", () => this.hideHover());
    this.canvas.addEventListener("dblclick", () => this.resetZoom());
    this.resizeObserver = new ResizeObserver(() => this.hideHover());
    this.resizeObserver.observe(this.area);
  }

  destroy() { this.resizeObserver.disconnect(); }

  setData(counts, energies = null) {
    this.setCurves([{label: "Counts", counts, color: "#2563eb"}], energies);
  }

  setCurves(curves, energies, linearThreshold = null) {
    this.curves = curves;
    this.counts = curves[0].counts;
    this.linearThreshold = linearThreshold;
    this.start = energies ? energies[0] : 0;
    this.step = energies ? energies[1]-energies[0] : 1;
    this.canvas.hidden = false;
    this.resetZoom();
  }

  clear() {
    this.counts = [];
    this.curves = [];
    this.linearThreshold = null;
    this.markers = [];
    this.dragging = null;
    this.geometry = null;
    this.canvas.hidden = true;
    this.tooltip.hidden = true;
  }

  resetZoom() {
    this.view = {left: 0, right: Math.max(1, this.counts.length-1)};
    this.hideHover();
  }

  hideHover() { this.tooltip.hidden = true; this.draw(); }

  position(event) {
    const rect = this.canvas.getBoundingClientRect();
    return {x: event.clientX-rect.left, y: event.clientY-rect.top};
  }

  inside({x, y}) {
    if (!this.geometry) return false;
    const {box} = this.geometry;
    return x >= box.left && x <= box.right && y >= box.top && y <= box.bottom;
  }

  channelAt(x) {
    const {box} = this.geometry;
    return Math.max(0, Math.min(this.counts.length-1, Math.round(this.view.left +
      (x-box.left)/(box.right-box.left)*(this.view.right-this.view.left))));
  }

  moveView(left, span) {
    this.view.left = Math.max(0, Math.min(left, this.counts.length-1-span));
    this.view.right = this.view.left + span;
    this.hideHover();
  }

  zoom(event) {
    if (!this.counts.length || !this.inside(this.position(event))) return;
    event.preventDefault();
    const {box} = this.geometry, span = this.view.right-this.view.left;
    const fraction = (this.position(event).x-box.left)/(box.right-box.left);
    const next = Math.max(Math.min(8, this.counts.length-1), Math.min(this.counts.length-1,
      span * (event.deltaY > 0 ? 1.3 : 1/1.3)));
    this.moveView(this.view.left + fraction*span - fraction*next, next);
  }

  pointerMove(event) {
    if (!this.geometry || !this.counts.length) return;
    const {x, y} = this.position(event), {box} = this.geometry;
    if (this.dragging) {
      if (Math.abs(x-this.dragging.x) > 3) this.dragging.moved = true;
      if (this.dragging.moved) this.moveView(this.dragging.left -
        (x-this.dragging.x)/(box.right-box.left)*this.dragging.span, this.dragging.span);
      return;
    }
    if (!this.inside({x, y})) { this.hideHover(); return; }
    const channel = this.channelAt(x);
    const coordinate = this.start + this.step*channel;
    const axis = this.label === "Channel" ? `Channel: ${channel}` : `Energy: ${coordinate.toFixed(4)} keV`;
    const values = this.curves.filter(curve => curve.visible !== false && Number.isFinite(curve.counts[channel])).map(curve =>
      `${curve.label}: ${curve.counts[channel].toLocaleString("en-US", {maximumFractionDigits: 2})}`);
    this.tooltip.textContent = [axis, ...values].join("\n");
    this.tooltip.hidden = false;
    this.tooltip.style.left = `${Math.max(0, Math.min(x+15, this.area.clientWidth-this.tooltip.offsetWidth))}px`;
    this.tooltip.style.top = `${Math.max(0, y-this.tooltip.offsetHeight-10)}px`;
    this.draw(channel);
  }

  draw(hover = null) {
    if (!this.counts.length || this.canvas.hidden) return;
    const width = this.area.clientWidth, height = this.area.clientHeight;
    const ratio = window.devicePixelRatio || 1, ctx = this.context;
    this.canvas.width = Math.round(width*ratio);
    this.canvas.height = Math.round(height*ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.geometry = drawSpectrum(ctx, width, height, {
      curves: this.curves, view: this.view, start: this.start, step: this.step, label: this.label,
      logarithmic: this.log.checked, linearThreshold: this.linearThreshold, markers: this.markers,
    }, hover);
  }
}

function drawSpectrum(ctx, width, height, specification, hover = null) {
  const {curves, view, start, step, label, logarithmic, linearThreshold, markers} = specification;
  const box = {left: 62, top: 18, right: width-15, bottom: height-45};
  const threshold = logarithmic ? linearThreshold : null;
  // Screen transforms only: signed corrected values are never clipped or changed.
  const transform = value => {
    if (!logarithmic) return value;
    if (threshold !== null) return Math.abs(value) <= threshold ? value/threshold :
      Math.sign(value)*(1+Math.log10(Math.abs(value)/threshold));
    return Math.sign(value)*Math.log10(1+Math.abs(value));
  };
  const inverse = value => {
    if (!logarithmic) return value;
    if (threshold !== null) return Math.abs(value) <= 1 ? value*threshold :
      Math.sign(value)*threshold*Math.pow(10,Math.abs(value)-1);
    return Math.sign(value)*(Math.pow(10,Math.abs(value))-1);
  };
  const visible = curves.filter(curve => curve.visible !== false);
  let ymin = 0, ymax = 0;
  for (const curve of visible) {
    for (let i = Math.floor(view.left); i <= Math.ceil(view.right); i++) {
      if (!Number.isFinite(curve.counts[i])) continue;
      const value = transform(curve.counts[i]);
      ymin = Math.min(ymin,value); ymax = Math.max(ymax,value);
    }
  }
  ymin *= 1.05; ymax = ymax*1.07 || 1;
  const px = i => box.left + (i-view.left)/(view.right-view.left)*(box.right-box.left);
  const py = count => box.bottom - (transform(count)-ymin)/(ymax-ymin)*(box.bottom-box.top);
  ctx.font = "11px Segoe UI, Arial";
  ctx.lineWidth = 1;
  if (threshold !== null) {
    ctx.fillStyle = "#edf7f3";
    const top = Math.max(box.top,py(threshold)), bottom = Math.min(box.bottom,py(-threshold));
    ctx.fillRect(box.left,top,box.right-box.left,Math.max(0,bottom-top));
  }
  for (let tick = 0; tick <= 4; tick++) {
    const y = box.bottom - tick/4*(box.bottom-box.top);
    ctx.strokeStyle = "#e9eef6";
    ctx.beginPath(); ctx.moveTo(box.left,y); ctx.lineTo(box.right,y); ctx.stroke();
    const value = inverse(ymin+(ymax-ymin)*tick/4);
    ctx.fillStyle = "#718198"; ctx.textAlign = "right";
    ctx.fillText(value.toLocaleString("en-US", {notation: Math.abs(value) >= 10000 ? "compact" : "standard",
      maximumFractionDigits: Math.abs(value) < 10 ? 1 : 0}), box.left-9, y+4);
    const i = view.left + tick/4*(view.right-view.left);
    const coordinate = start + step*i;
    ctx.textAlign = "center";
    ctx.fillText(label === "Channel" ? Math.round(coordinate).toLocaleString("en-US") :
      coordinate.toFixed(2), px(i), box.bottom+21);
  }
  ctx.fillStyle = "#64748b"; ctx.textAlign = "center";
  ctx.fillText(label, (box.left+box.right)/2, height-5);
  ctx.save(); ctx.translate(13,(box.top+box.bottom)/2); ctx.rotate(-Math.PI/2);
  ctx.fillText(threshold !== null ? "Counts (symlog)" : logarithmic ? "Counts (log scale)" : "Counts",0,0); ctx.restore();
  ctx.save();
  ctx.beginPath(); ctx.rect(box.left,box.top,box.right-box.left,box.bottom-box.top); ctx.clip();
  for (const curve of visible) {
    ctx.lineWidth = curve.lineWidth ?? 1;
    ctx.strokeStyle = curve.color;
    ctx.beginPath();
    let previous = false;
    for (let i = Math.floor(view.left); i <= Math.ceil(view.right); i++) {
      const current = Number.isFinite(curve.counts[i]);
      if (current && previous) ctx.lineTo(px(i),py(curve.counts[i]));
      else if (current) ctx.moveTo(px(i),py(curve.counts[i]));
      previous = current;
    }
    ctx.stroke();
  }
  if (ymin < 0) {
    ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(box.left,py(0)); ctx.lineTo(box.right,py(0)); ctx.stroke();
    ctx.setLineDash([]);
  }
  for (const marker of markers) {
    const x = px(marker.channel);
    if (x < box.left || x > box.right) continue;
    ctx.strokeStyle = marker.color || "#d97706"; ctx.setLineDash([4,4]);
    ctx.beginPath(); ctx.moveTo(x,box.top); ctx.lineTo(x,box.bottom); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = marker.color || "#b45309"; ctx.textAlign = "left";
    const textWidth = Math.min(ctx.measureText(marker.label).width, box.right - box.left - 10);
    ctx.fillText(marker.label, Math.min(x + 5, box.right - textWidth - 4),
      box.top + 12 + (marker.row || 0) * 14, textWidth);
  }
  if (hover !== null && visible.length) {
    const x = px(hover), y = py(visible[0].counts[hover]);
    ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([3,3]);
    ctx.beginPath(); ctx.moveTo(x,box.top); ctx.lineTo(x,box.bottom);
    ctx.moveTo(box.left,y); ctx.lineTo(box.right,y); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = "#2563eb";
    ctx.beginPath(); ctx.arc(x,y,3,0,2*Math.PI); ctx.fill();
  }
  ctx.restore();
  return {box, px, py};
}
