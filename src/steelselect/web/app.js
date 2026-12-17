"use strict";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const TARGETS = { yield_strength_mpa: "Yield strength", tensile_strength_mpa: "Tensile strength" };
const GRADE_ELEMENTS = ["C", "Mn", "Si", "Cr", "Ni", "Mo", "V", "Cu"];
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

/* Every composition input of the model. `max` is the end of the slider, set
   past the training maximum so the out-of-range part of the track is visible.
   Hints are short, standard textbook effects of each element. */
const ELEMENTS = [
  { el: "C", name: "Carbon", value: 0.2, step: 0.01, max: 1.5, hint: "Main strengthener; lowers ductility and weldability" },
  { el: "Mn", name: "Manganese", value: 0.8, step: 0.01, max: 2.5, hint: "Strengthens ferrite, raises hardenability" },
  { el: "Si", name: "Silicon", value: 0.25, step: 0.01, max: 2.5, hint: "Deoxidiser, strengthens ferrite" },
  { el: "Cr", name: "Chromium", value: 0, step: 0.05, max: 4, hint: "Raises hardenability and wear resistance" },
  { el: "Ni", name: "Nickel", value: 0, step: 0.05, max: 5, hint: "Raises toughness, also at low temperature" },
  { el: "Mo", name: "Molybdenum", value: 0, step: 0.01, max: 1.5, hint: "Raises hardenability, resists temper embrittlement" },
  { el: "V", name: "Vanadium", value: 0, step: 0.01, max: 0.75, hint: "Forms fine carbides, refines grain", trace: true },
  { el: "Cu", name: "Copper", value: 0, step: 0.01, max: 1.5, hint: "Improves atmospheric corrosion resistance", trace: true },
  { el: "Al", name: "Aluminium", value: 0, step: 0.01, max: 1.5, hint: "Deoxidiser, refines grain", trace: true },
  { el: "N", name: "Nitrogen", value: 0, step: 0.001, max: 0.05, hint: "Interstitial strengthener; can lower toughness", trace: true },
  { el: "Ti", name: "Titanium", value: 0, step: 0.01, max: 0.75, hint: "Ties up nitrogen, refines grain", trace: true },
  { el: "Zr", name: "Zirconium", value: 0, step: 0.005, max: 0.15, hint: "Deoxidiser, controls sulfide shape", trace: true },
  { el: "Nb", name: "Niobium", value: 0, step: 0.005, max: 0.2, hint: "Microalloying: refines grain, strengthens", trace: true },
  { el: "B", name: "Boron", value: 0, step: 0.0005, max: 0.015, hint: "A few ppm raise hardenability strongly", trace: true },
  { el: "Co", name: "Cobalt", value: 0, step: 0.01, max: 0.5, hint: null, trace: true },
];

/* All text goes in through textContent, never innerHTML. */
function el(tag, text, attributes = {}) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  return node;
}

function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

const number = (value, digits = 0) => (value === null || value === undefined ? "-" : Number(value).toFixed(digits));
const percent = (fraction) => `${(100 * fraction).toFixed(1)}%`;
const decimals = (step) => (String(step).split(".")[1] || "").length;
const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

async function api(path, body, signal) {
  const options = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal }
    : { signal };
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Cannot reach the server. Check that it is running, then try again.");
  }
  const data = await response.json().catch(() => null);
  if (response.ok && data) return data;
  const detail = data && data.detail;
  if (Array.isArray(detail)) {
    throw new Error(detail.map((d) => `${d.loc.slice(1).join(" ")}: ${d.msg}`).join("; "));
  }
  throw new Error(typeof detail === "string" ? detail : `Request failed (status ${response.status}).`);
}

/* One request at a time per panel: a newer one aborts the older one.
   Live panels (quiet) show a busy state instead of a "Loading..." message,
   so screen readers are not flooded while a slider moves. */
function panel(name, render, { quiet = false } = {}) {
  let controller;
  return async (path, body) => {
    if (controller) controller.abort();
    controller = new AbortController();
    const { signal } = controller;
    const status = $(`${name}-status`);
    const error = $(`${name}-error`);
    const section = status.closest("section");
    if (!quiet) status.textContent = "Loading...";
    section.setAttribute("aria-busy", "true");
    try {
      const data = await api(path, body, signal);
      if (signal.aborted) return;
      error.hidden = true;
      render(data);
      status.textContent = "";
    } catch (failure) {
      if (signal.aborted) return;
      status.textContent = "";
      error.textContent = failure.message;
      error.hidden = false;
      const result = $(`${name}-result`);
      if (result) result.hidden = true;
    }
    section.removeAttribute("aria-busy");
  };
}

function debounce(fn, wait) {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), wait); };
}

/* ---------- Slider component ----------
   A real <input type="range"> sits on top of a drawn track, so keyboard,
   touch and screen readers get the native control. A number box next to it
   takes exact values, including ones past the end of the slider. */

function tickInterval(max) {
  const choices = [0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 2.5, 5, 10, 25, 50, 100, 200, 250, 500];
  return choices.find((c) => max / c <= 10) || max / 10;
}

function makeSlider({ id, boxId, label, symbol, hint, value, step, min = 0, max, unit, unitLabel, onChange }) {
  const digits = decimals(step);
  const root = el("div", null, { class: "slider" });
  const head = el("div", null, { class: "slider-head" });
  const nameLabel = el("label", null, { for: id, id: `${id}-label` });
  nameLabel.append(el("span", label, { class: "slider-name" }));
  if (symbol) nameLabel.append(" ", el("span", symbol, { class: "slider-symbol" }));
  const boxWrap = el("span", null, { class: "slider-box" });
  const box = el("input", null, {
    id: boxId, type: "number", inputmode: "decimal", min: String(min), max: unit === "wt%" ? "100" : String(max),
    step: "any", value: value.toFixed(digits), required: "", "aria-label": `${label}${symbol ? ` (${symbol})` : ""}, exact value in ${unitLabel}`,
  });
  boxWrap.append(box, el("span", unit, { class: "slider-unit", "aria-hidden": "true" }));
  head.append(nameLabel, boxWrap);
  root.append(head);
  const describedBy = [];
  /* Always present (empty when there is no hint) so the subgrid rows line up. */
  root.append(el("p", hint || "", { class: "slider-hint", id: `${id}-hint` }));
  if (hint) describedBy.push(`${id}-hint`);

  const wrap = el("div", null, { class: "track-wrap" });
  const track = el("div", null, { class: "track", "aria-hidden": "true" });
  const zone = el("span", null, { class: "zone" });
  const fill = el("span", null, { class: "fill" });
  const ticks = el("span", null, { class: "ticks" });
  const interval = tickInterval(max - min);
  for (let t = min; t <= max + interval / 1000; t += interval) {
    ticks.append(el("i", null, { style: `left:${(100 * (t - min)) / (max - min)}%` }));
  }
  track.append(zone, fill, ticks);
  const range = el("input", null, { id, type: "range", min: String(min), max: String(max), step: String(step), value: String(value) });
  const bubble = el("span", null, { class: "bubble", "aria-hidden": "true" });
  wrap.append(track, range, bubble);
  root.append(wrap);

  const scale = el("div", null, { class: "slider-scale", "aria-hidden": "true" });
  const trainingNote = el("span", null, { class: "training", id: `${id}-range` });
  scale.append(el("span", number(min, min % 1 ? digits : 0), { class: "end" }), trainingNote, el("span", String(max), { class: "end" }));
  root.append(scale);
  describedBy.push(`${id}-range`);
  range.setAttribute("aria-describedby", describedBy.join(" "));

  const state = { value, training: null, animation: 0 };

  function paint(shown) {
    const position = (clamp(shown, min, max) - min) / (max - min);
    wrap.style.setProperty("--p", position.toFixed(4));
    bubble.textContent = `${number(state.value, digits)} ${unit}`;
    const outside = state.training && (state.value > state.training.max || state.value < state.training.min);
    root.classList.toggle("is-outside", Boolean(outside));
    range.setAttribute("aria-valuetext", `${number(state.value, digits)} ${unitLabel}${outside ? ", outside the training range" : ""}`);
  }

  /* Glide the thumb to a typed value; jump when motion is reduced. */
  function glideTo(target) {
    cancelAnimationFrame(state.animation);
    const from = Number(range.value);
    const to = clamp(target, min, max);
    if (reducedMotion.matches || from === to) { range.value = String(to); paint(to); return; }
    const start = performance.now(), duration = 260;
    const frame = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const shown = from + (to - from) * (1 - (1 - t) ** 3);
      range.value = String(shown);
      paint(shown);
      if (t < 1) state.animation = requestAnimationFrame(frame);
      else { range.value = String(to); paint(to); }
    };
    state.animation = requestAnimationFrame(frame);
  }

  range.addEventListener("input", () => {
    cancelAnimationFrame(state.animation);
    state.value = Number(range.value);
    box.value = state.value.toFixed(digits);
    paint(state.value);
    onChange(state.value);
  });
  box.addEventListener("input", () => {
    if (box.value === "" || !box.checkValidity()) return;
    state.value = Number(box.value);
    glideTo(state.value);
    onChange(state.value);
  });
  box.addEventListener("blur", () => { if (box.value === "") box.value = state.value.toFixed(digits); });

  /* Shift + arrow keys move ten steps. */
  range.addEventListener("keydown", (event) => {
    const direction = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
    if (!event.shiftKey || !direction) return;
    event.preventDefault();
    const next = clamp(Number(range.value) + direction * step * 10, min, max);
    range.value = String(Number(next.toFixed(digits)));
    range.dispatchEvent(new Event("input", { bubbles: true }));
  });

  /* Dragging state for the thumb ring and the bubble. */
  const release = () => root.classList.remove("is-dragging");
  range.addEventListener("pointerdown", () => root.classList.add("is-dragging"));
  window.addEventListener("pointerup", release);
  window.addEventListener("pointercancel", release);

  paint(value);
  return {
    root,
    get value() { return state.value; },
    setTraining(low, high) {
      state.training = { min: low, max: high };
      wrap.style.setProperty("--z0", ((clamp(low, min, max) - min) / (max - min)).toFixed(4));
      wrap.style.setProperty("--z1", ((clamp(high, min, max) - min) / (max - min)).toFixed(4));
      trainingNote.textContent = high > low ? `Training data ${low} to ${high}` : "Not in the training data";
      paint(Number(range.value));
    },
  };
}

/* ---------- Composition sliders ---------- */

const sliders = {};
const schedulePredict = debounce(() => predictNow(), 250);

for (const spec of ELEMENTS) {
  const slider = makeSlider({
    id: `slider-${spec.el}`, boxId: `comp-${spec.el}`, label: spec.name, symbol: spec.el, hint: spec.hint,
    value: spec.value, step: spec.step, max: spec.max, unit: "wt%", unitLabel: `wt% ${spec.name.toLowerCase()}`,
    onChange: (value) => {
      if (spec.el === "C") heatBillet(value);
      schedulePredict();
    },
  });
  slider.root.dataset.element = spec.el;
  sliders[spec.el] = slider;
  $(spec.trace ? "trace-sliders" : "main-sliders").append(slider.root);
}

/* ---------- Hero bar: heat colour follows carbon ---------- */

let carbonMax = 1.1;
let billetHeat = 0;
const HEAT = [
  [0, [93, 102, 110]], [0.2, [104, 70, 62]], [0.42, [150, 40, 26]],
  [0.62, [212, 74, 26]], [0.82, [255, 122, 47]], [1, [255, 186, 112]],
];

function heatColour(t) {
  for (let i = 1; i < HEAT.length; i += 1) {
    const [t1, c1] = HEAT[i];
    const [t0, c0] = HEAT[i - 1];
    if (t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return c0.map((c, k) => Math.round(c + (c1[k] - c) * f));
    }
  }
  return HEAT[HEAT.length - 1][1];
}

// Ticks every 0.1 wt% carbon across the training range, labelled at 0, each
// quarter and the maximum, so the bar's colour reads against a real scale.
function drawGauge() {
  const gauge = $("billet-gauge");
  gauge.querySelectorAll("i, b").forEach((n) => n.remove());
  const ticks = Math.round(carbonMax / 0.1);
  for (let k = 0; k <= ticks; k += 1) {
    const at = Math.min(k * 0.1, carbonMax) / carbonMax;
    const tick = document.createElement("i");
    tick.style.left = `${at * 100}%`;
    gauge.append(tick);
  }
  const marks = [];
  for (let v = 0; v <= carbonMax - 0.15; v += 0.2) marks.push(v);
  marks.push(carbonMax);
  for (const v of marks) {
    const label = document.createElement("b");
    label.style.left = `${(v / carbonMax) * 100}%`;
    label.textContent = number(v, 1);
    gauge.append(label);
  }
}

function paintBillet(t) {
  billetHeat = t;
  const [r, g, b] = heatColour(t);
  const billet = $("billet");
  billet.style.setProperty("--heat", `rgb(${r} ${g} ${b})`);
  billet.style.setProperty("--glow", (t * t).toFixed(3));
  $("billet-gauge").style.setProperty("--t", t.toFixed(4));
}

let billetFrame = 0;
function heatBillet(carbon, { from } = {}) {
  $("billet-carbon").textContent = number(carbon, 2);
  const target = clamp(carbon / carbonMax, 0, 1);
  cancelAnimationFrame(billetFrame);
  const start = from ?? billetHeat;
  if (reducedMotion.matches) { paintBillet(target); return; }
  const begin = performance.now(), duration = from === undefined ? 300 : 1600;
  const step = (now) => {
    const t = Math.min(1, (now - begin) / duration);
    paintBillet(start + (target - start) * (1 - (1 - t) ** 3));
    if (t < 1) billetFrame = requestAnimationFrame(step);
  };
  billetFrame = requestAnimationFrame(step);
}

/* ---------- Segmented route controls ---------- */

function segments(container, name, options, checked, onChange) {
  container.replaceChildren(...options.map(({ id, label }) => {
    const option = el("label", null, { class: "segment" });
    const input = el("input", null, { type: "radio", name, value: id, id: `${name}-${id || "none"}` });
    if (id === checked) input.checked = true;
    input.addEventListener("change", onChange);
    option.append(input, el("span", label));
    return option;
  }));
}

const checkedValue = (name) => (document.querySelector(`input[name="${name}"]:checked`) || {}).value;

/* ---------- Metadata, hero stats, method section ---------- */

function renderMeta(meta) {
  const routes = meta.processing_types.map((r) => ({ id: r.id, label: r.name }));
  const defaultRoute = routes.some((r) => r.id === "normalized") ? "normalized" : routes[0].id;
  segments($("predict-route-options"), "route", routes, defaultRoute, schedulePredict);
  segments($("phase-route-options"), "phase-route", [{ id: "", label: "Not specified" }, ...routes], "", updatePhases);

  $("rec-route-list").replaceChildren(...meta.processing_types.map((route) => {
    const label = el("label");
    label.append(el("input", null, { type: "checkbox", name: "route", value: route.id, id: `rec-route-${route.id}` }), ` ${route.name}`);
    return label;
  }));

  for (const [element, range] of Object.entries(meta.training_ranges)) {
    if (sliders[element]) sliders[element].setTraining(range.min, range.max);
  }
  carbonMax = meta.training_ranges.C ? meta.training_ranges.C.max : carbonMax;
  drawGauge();
  heatBillet(sliders.C.value, { from: 0 });

  const elementCount = Object.keys(meta.training_ranges).length;
  $("hero-stats").textContent =
    `Trained on ${meta.n_rows} handbook records covering ${meta.n_unique_compositions} compositions, `
    + `${elementCount} elements and ${meta.processing_types.length} processing routes.`;
  $("hero-stats").hidden = false;

  $("data-summary").textContent =
    `${meta.n_rows} records covering ${meta.n_unique_compositions} unique compositions.`;

  $("metrics-table").tBodies[0].replaceChildren(...Object.entries(TARGETS).map(([target, label]) => {
    const m = meta.metrics[target];
    const row = el("tr", null, { "data-target": target });
    row.append(
      el("th", label, { scope: "row" }),
      el("td", `${number(m.mae_mean, 1)} \u00b1 ${number(m.mae_std, 1)}`),
      el("td", `${number(m.rmse_mean, 1)} \u00b1 ${number(m.rmse_std, 1)}`),
      el("td", `${number(m.r2_mean, 2)} \u00b1 ${number(m.r2_std, 2)}`),
    );
    return row;
  }));

  const routeFeature = (name) => (name === "processing_type" ? "Processing" : name);
  $("importance-charts").replaceChildren(...Object.entries(TARGETS).map(([target, label]) => {
    const rows = [...meta.permutation_importance[target]]
      .sort((a, b) => b.importance_mean - a.importance_mean).slice(0, 8);
    const max = Math.max(...rows.map((r) => r.importance_mean + r.importance_std), 0.01);
    const left = 90, width = 330, step = 26;
    const x = (value) => left + (Math.max(value, 0) / max) * width;
    const chart = svg("svg", { viewBox: `0 0 480 ${rows.length * step}`, role: "img",
      "aria-label": `${label} feature importance: ` + rows.map((r) => `${routeFeature(r.feature)} ${r.importance_mean.toFixed(2)}`).join(", ") });
    rows.forEach((r, i) => {
      const mid = i * step + step / 2;
      chart.append(
        svg("text", { x: left - 8, y: mid + 5, "text-anchor": "end" }, routeFeature(r.feature)),
        svg("rect", { class: "bar", x: left, y: mid - 8, width: x(r.importance_mean) - left, height: 16 }),
        svg("line", { class: "whisker", x1: x(r.importance_mean - r.importance_std), x2: x(r.importance_mean + r.importance_std), y1: mid, y2: mid }),
        svg("text", { x: x(r.importance_mean + r.importance_std) + 6, y: mid + 5 }, r.importance_mean.toFixed(2)),
      );
    });
    const figure = el("figure", null, { "data-target": target });
    figure.append(el("figcaption", label), chart);
    return figure;
  }));
}

async function loadMeta() {
  $("meta-error").hidden = true;
  $("method-status").textContent = "Loading...";
  try {
    renderMeta(await api("/api/meta"));
    $("method-status").textContent = "";
    $("predict-submit").disabled = false;
    predictNow();
    updatePhases();
  } catch (failure) {
    $("method-status").textContent = "Model metrics are unavailable.";
    $("meta-error-text").textContent = failure.message;
    $("meta-error").hidden = false;
  }
}

/* ---------- Predict ---------- */

/* Common rule-of-thumb bands for the IIW carbon equivalent. */
function weldabilityNote(ce) {
  if (ce <= 0.4) return "Generally good weldability (rule of thumb: CE up to 0.40).";
  if (ce <= 0.6) return "Weldable with care: preheat and low-hydrogen consumables are often needed (CE 0.40 to 0.60).";
  return "Difficult to weld: high cracking risk without preheat and post-weld heat treatment (CE above 0.60).";
}

/* Count a number up to its final text. The last frame always writes exactly
   number(value, digits), so the shown value never differs from the API's. */
function countUp(node, value, digits = 0) {
  const final = number(value, digits);
  cancelAnimationFrame(node.countFrame);
  const from = Number(node.dataset.shown);
  node.dataset.shown = value;
  if (reducedMotion.matches || !Number.isFinite(Number(value))) { node.textContent = final; return; }
  const start = performance.now(), duration = 650;
  const origin = Number.isFinite(from) ? from : 0;
  const step = (now) => {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - (1 - t) ** 3;
    node.textContent = t < 1 ? (origin + (value - origin) * eased).toFixed(digits) : final;
    if (t < 1) node.countFrame = requestAnimationFrame(step);
  };
  node.countFrame = requestAnimationFrame(step);
}

const runPredict = panel("predict", (data) => {
  const pairs = [["yield", "yield_strength_mpa"], ["tensile", "tensile_strength_mpa"]];
  /* One scale for both bars, so their ranges can be compared by eye. */
  const top = Math.max(...pairs.map(([, t]) => data[t] + data.typical_error_mpa[t]));
  const scale = Math.ceil((top * 1.1) / 100) * 100 || 100;
  const at = (mpa) => `${(100 * Math.min(Math.max(mpa, 0), scale) / scale).toFixed(2)}%`;
  for (const [key, target] of pairs) {
    const value = data[target], error = data.typical_error_mpa[target];
    /* Built from the rounded figures shown, so the on-screen sum adds up. */
    const low = Math.max(0, Math.round(value) - Math.round(error)), high = Math.round(value) + Math.round(error);
    countUp($(`${key}-value`), value);
    $(`${key}-value`).dataset.exact = value;
    $(`${key}-error`).textContent = `\u00b1 ${number(error)} MPa typical error,`;
    $(`${key}-range`).textContent = `range ${number(low)} to ${number(high)} MPa`;
    const bar = $(`${key}-bar`);
    bar.style.setProperty("--lo", at(low));
    bar.style.setProperty("--hi", at(high));
    bar.style.setProperty("--mark", at(value));
    bar.closest(".figure").querySelector(".range-max").textContent = `${scale} MPa`;
  }
  countUp($("ce-value"), data.carbon_equivalent, 2);
  $("ce-note").textContent = weldabilityNote(data.carbon_equivalent);
  $("predict-warning-list").replaceChildren(
    ...data.warnings.map((w) => el("li", w.message, { "data-field": w.field })),
  );
  $("predict-warnings").hidden = data.warnings.length === 0;
  $("predict-result").hidden = false;
}, { quiet: true });

function currentComposition() {
  return Object.fromEntries(Object.entries(sliders).map(([element, slider]) => [element, slider.value]));
}

function predictNow() {
  if ($("predict-submit").disabled || !checkedValue("route")) return;
  const form = $("predict-form");
  const invalid = [...form.querySelectorAll("input[type=number]")].find((box) => !box.checkValidity());
  if (invalid) {
    const details = invalid.closest("details");
    if (details) details.open = true;
    $("predict-error").textContent = `${invalid.getAttribute("aria-label").split(",")[0]} needs a number from 0 to 100.`;
    $("predict-error").hidden = false;
    return;
  }
  runPredict("/api/predict", { composition: currentComposition(), processing_type: checkedValue("route") });
}

$("predict-form").addEventListener("submit", (event) => {
  event.preventDefault();
  predictNow();
});

/* ---------- Phase analysis ---------- */

let phaseCarbon, phaseTemperature;

function drawDiagram(data) {
  const chart = $("fec-diagram");
  const { lines, eutectoid, x_range: xr, y_range: yr } = data.diagram;
  const left = 56, right = 462, top = 12, bottom = 310;
  const x = (c) => left + ((c - xr[0]) / (xr[1] - xr[0])) * (right - left);
  const y = (t) => bottom - ((t - yr[0]) / (yr[1] - yr[0])) * (bottom - top);

  /* The boundaries are drawn once; later updates only move the marker. */
  if (!chart.dataset.drawn) {
    const add = (tag, attributes, text) => chart.appendChild(svg(tag, attributes, text));
    add("path", { class: "axis", d: `M${left} ${top}V${bottom}H${right}` });
    for (const c of [0, 0.5, 1, 1.5, 2]) add("text", { x: x(c), y: bottom + 18, "text-anchor": "middle" }, c);
    for (const t of [0, 300, 600, 900, 1200]) add("text", { x: left - 8, y: y(t) + 5, "text-anchor": "end" }, t);
    add("text", { x: (left + right) / 2, y: 350, "text-anchor": "middle" }, "Carbon, wt%");
    add("text", { x: 12, y: (top + bottom) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(top + bottom) / 2})` }, "Temperature, \u00b0C");
    for (const [name, points] of Object.entries(lines)) {
      add("polyline", { class: "boundary", "data-line": name, points: points.map(([c, t]) => `${x(c)},${y(t)}`).join(" ") });
    }
    add("text", { x: right, y: y(727) - 6, "text-anchor": "end" }, "A1");
    add("text", { x: x(0.3) + 6, y: y(870) - 4 }, "A3");
    add("text", { x: x(1.45) - 8, y: y(940) - 6, "text-anchor": "end" }, "Acm");
    add("text", { x: x(0.9), y: y(1060), "text-anchor": "middle" }, "Austenite");
    add("text", { x: x(1.4), y: y(400), "text-anchor": "middle" }, "Ferrite + cementite");
    add("circle", { class: "point", cx: x(eutectoid.carbon), cy: y(eutectoid.temperature_celsius), r: 4 });
    add("text", { x: x(eutectoid.carbon), y: y(eutectoid.temperature_celsius) + 18, "text-anchor": "middle" }, `Eutectoid ${eutectoid.carbon} %C`);
    add("line", { class: "marker-line", id: "fec-marker-line", x1: x(0), x2: x(0), y1: top, y2: bottom });
    add("circle", { class: "marker", id: "fec-marker", cx: x(0), cy: y(0), r: 7 });
    chart.dataset.drawn = "true";
  }

  const mx = x(data.carbon), my = y(data.temperature_celsius);
  const line = $("fec-marker-line"), marker = $("fec-marker");
  line.setAttribute("x1", mx); line.setAttribute("x2", mx);
  marker.setAttribute("cx", mx); marker.setAttribute("cy", my);
  marker.setAttribute("data-carbon", data.carbon);
  marker.setAttribute("data-temperature", data.temperature_celsius);
  $("fec-desc").textContent = `Marker at ${data.carbon} wt% carbon and ${data.temperature_celsius} degrees Celsius.`;
}

/* Rows are kept between updates so the bars glide to new widths as the sliders move. */
function fractionRows(table, fractions) {
  const body = table.tBodies[0];
  const old = new Map([...body.rows].map((row) => [row.dataset.phase, row]));
  body.replaceChildren(...Object.entries(fractions).map(([key, value]) => {
    let row = old.get(key);
    if (!row) {
      row = el("tr", null, { "data-phase": key });
      const name = key.replace(/_/g, " ");
      const track = el("span", null, { class: "frac-track" });
      track.append(el("span", null, { class: "frac-bar" }));
      const barCell = el("td", null, { class: "frac", "aria-hidden": "true" });
      barCell.append(track);
      row.append(el("th", name[0].toUpperCase() + name.slice(1), { scope: "row" }), el("td"), barCell);
    }
    row.cells[1].textContent = percent(value);
    const bar = row.querySelector(".frac-bar");
    requestAnimationFrame(() => bar.style.setProperty("--f", clamp(value, 0, 1)));
    return row;
  }));
}

const runPhases = panel("phases", (data) => {
  drawDiagram(data);
  fractionRows($("phase-table"), data.phase_fractions);
  fractionRows($("micro-table"), data.microconstituents);
  $("lever-working").replaceChildren(...data.working.map((step) => el("li", step)));
  $("phases-warning").textContent = data.warning || "";
  $("phases-warning").hidden = !data.warning;
  $("phases-result").hidden = false;
}, { quiet: true });

const requestPhases = debounce(() => runPhases("/api/phases", {
  carbon: phaseCarbon.value,
  temperature_celsius: phaseTemperature.value,
  processing_type: checkedValue("phase-route") || null,
}), 120);

function updatePhases() { requestPhases(); }

phaseCarbon = makeSlider({ id: "phase-carbon", boxId: "phase-carbon-box", label: "Carbon", symbol: "C", value: 0.4, step: 0.01, max: 2.14,
  unit: "wt%", unitLabel: "wt% carbon", onChange: updatePhases });
phaseTemperature = makeSlider({ id: "phase-temperature", boxId: "phase-temperature-box", label: "Temperature", value: 25, step: 1, max: 1147,
  unit: "\u00b0C", unitLabel: "degrees Celsius", onChange: updatePhases });
$("phase-sliders").append(phaseCarbon.root, phaseTemperature.root);
$("phase-carbon-box").max = "2.14";
$("phase-temperature-box").max = "1147";
$("phases-form").addEventListener("submit", (event) => event.preventDefault());

/* ---------- Recommend ---------- */

const runRecommend = panel("recommend", (data) => {
  const found = data.results.length > 0;
  $("recommend-result").hidden = !found;
  $("recommend-empty").hidden = found;
  if (!found) {
    $("recommend-empty").textContent =
      "No grade in the dataset meets all of these limits. Try a lower minimum strength, a higher carbon limit or more processing routes.";
    return;
  }
  const headings = ["Grade", "Route", "Condition", "Yield", "Tensile", "Ductility %", "CE", ...GRADE_ELEMENTS, "Matching records"];
  $("recommend-head").replaceChildren(...headings.map((h) => el("th", h, { scope: "col" })));
  $("recommend-body").replaceChildren(...data.results.map((r) => {
    const row = el("tr", null, { "data-grade": r.name, "data-route": r.processing_type });
    row.append(el("th", r.name, { scope: "row" }));
    const cells = [r.processing_type_name, r.processing_condition || "-", number(r.yield_strength_mpa),
      number(r.tensile_strength_mpa), number(r.ductility_percent), number(r.carbon_equivalent, 2),
      ...GRADE_ELEMENTS.map((e) => number(r.composition[e], 2)), r.matching_records];
    row.append(...cells.map((c) => el("td", c)));
    return row;
  }));
  $("recommend-status").dataset.summary = `Showing ${data.results.length} of ${data.total_matches} matching grades.`;
});

$("recommend-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const optional = (id) => ($(id).value === "" ? null : Number($(id).value));
  const routes = [...document.querySelectorAll("#rec-route-list input:checked")].map((box) => box.value);
  const status = $("recommend-status");
  delete status.dataset.summary;
  $("recommend-empty").hidden = true;
  await runRecommend("/api/recommend", {
    min_yield_mpa: Number($("rec-min-yield").value),
    min_tensile_mpa: Number($("rec-min-tensile").value),
    max_carbon: optional("rec-max-carbon"),
    max_carbon_equivalent: optional("rec-max-ce"),
    allowed_routes: routes.length ? routes : null,
    limit: Number($("rec-limit").value),
  });
  if (status.dataset.summary) status.textContent = status.dataset.summary;
});

/* ---------- Tabs ---------- */

const tabs = [...document.querySelectorAll('[role="tab"]')];

function showTab(id, { focus = false, animate = true } = {}) {
  if (!tabs.some((tab) => tab.getAttribute("aria-controls") === id)) id = "predict";
  for (const tab of tabs) {
    const active = tab.getAttribute("aria-controls") === id;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !active;
    if (active && focus) tab.focus();
  }
  const panelNode = $(id);
  panelNode.classList.remove("entering");
  if (animate && !reducedMotion.matches) {
    void panelNode.offsetWidth; /* restart the switch transition */
    panelNode.classList.add("entering");
  }
}

/* Bring the tool into view if the landing section is still showing. */
function scrollToTool() {
  const main = $("main");
  if (main.getBoundingClientRect().top > 80) {
    main.scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "start" });
  }
}

for (const tab of tabs) {
  tab.addEventListener("click", (event) => {
    event.preventDefault();
    const id = tab.getAttribute("aria-controls");
    history.replaceState(null, "", `#${id}`);
    showTab(id);
    scrollToTool();
  });
  tab.addEventListener("keydown", (event) => {
    const index = tabs.indexOf(tab);
    const next = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const target = tabs[(next + tabs.length) % tabs.length];
    history.replaceState(null, "", target.getAttribute("href"));
    showTab(target.getAttribute("aria-controls"), { focus: true });
  });
}

$("start").addEventListener("click", (event) => {
  event.preventDefault();
  history.replaceState(null, "", "#predict");
  showTab("predict", { animate: false });
  $("main").scrollIntoView({ behavior: reducedMotion.matches ? "auto" : "smooth", block: "start" });
  $("main").focus({ preventScroll: true });
});

window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));
showTab(location.hash.slice(1), { animate: false });

/* ---------- Cursor tilt on the result tiles (fine pointers only) ---------- */

const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)");
const tiltCards = [...document.querySelectorAll("[data-tilt]")];

/* The card's untransformed box. Hit-testing the tilted box would make the
   near edge slip out from under the cursor and the card flicker. */
function layoutBox(card) {
  const parent = card.offsetParent;
  if (parent === document.body) {
    return { left: card.offsetLeft - window.scrollX, top: card.offsetTop - window.scrollY, width: card.offsetWidth, height: card.offsetHeight };
  }
  const box = parent.getBoundingClientRect();
  return { left: box.left + parent.clientLeft + card.offsetLeft, top: box.top + parent.clientTop + card.offsetTop, width: card.offsetWidth, height: card.offsetHeight };
}

function setTilt(card, rx, ry) {
  card.style.setProperty("--rx", `${rx.toFixed(2)}deg`);
  card.style.setProperty("--ry", `${ry.toFixed(2)}deg`);
}

function resetTilt(card) {
  if (!card.classList.contains("is-tilting")) return;
  card.classList.remove("is-tilting");
  setTilt(card, 0, 0);
}

window.addEventListener("pointermove", (event) => {
  if (reducedMotion.matches || !finePointer.matches || event.pointerType !== "mouse") return;
  for (const card of tiltCards) {
    if (!card.offsetParent) continue; /* in a hidden tab */
    const box = layoutBox(card);
    const x = (event.clientX - box.left) / box.width - 0.5;
    const y = (event.clientY - box.top) / box.height - 0.5;
    if (Math.abs(x) > 0.5 || Math.abs(y) > 0.5) { resetTilt(card); continue; }
    const max = Math.min(Number(card.dataset.tilt) || 4, 6);
    card.classList.add("is-tilting");
    setTilt(card, -y * 2 * max, x * 2 * max);
  }
}, { passive: true });
document.documentElement.addEventListener("pointerleave", () => tiltCards.forEach(resetTilt));

$("meta-retry").addEventListener("click", loadMeta);
paintBillet(0);
loadMeta();
