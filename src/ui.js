import { MODELS, CLASS_COLORS } from './constants.js';
import { preprocessImage } from './preprocess.js';
import { decodeOutput } from './decode.js';
import { runTimed } from './infer.js';
import { drawDetections } from './renderer.js';
import { majorityVerdict, verdictLabel } from './verdict.js';

/**
 * Persistent notice text when a loaded model's class order could not be
 * verified, or null when every loaded model checked out. The check fails open
 * on purpose (some exports omit the metadata), so this is what stops a silent
 * fail-open: an export that relocates the names dict disarms the only guard
 * against mislabelling every detection, and the page must say so.
 */
export function classOrderNotice(handles) {
  const unverified = Object.values(handles ?? {})
    .filter((h) => h && h.classOrderVerified === false)
    .map((h) => h.name);
  if (unverified.length === 0) return null;
  return `Class labels could not be verified against the model file `
    + `(${unverified.join(', ')}). Detections are labelled from the app's `
    + `built-in class order, which may not match this export.`;
}

/**
 * Badge text for the backend the session actually got. WASM and WebGPU numbers
 * are not comparable and must not appear to be (DESIGN_SPEC §7.5).
 */
export function backendLabel(backend) {
  return backend === 'webgpu'
    ? 'WebGPU (fast)'
    : 'WebAssembly (slower — no usable WebGPU device in this browser)';
}

export function formatMetrics(result) {
  return {
    time: `${result.medianMs.toFixed(1)} ms`,
    fps: result.fps.toFixed(1),
    count: String(result.detections.length),
    params: result.spec.params,
    size: `${(result.spec.bytes / 1e6).toFixed(1)} MB`,
  };
}

export function buildShell() {
  const root = document.getElementById('app');
  root.innerHTML = `
    <header class="head">
      <h1>Coffee Leaf Disease Detection</h1>
      <p class="sub">YOLOv12-s vs YOLOv12-l, running entirely in your browser.
         No image leaves your device.</p>
      <p class="backend">Backend: <span id="backend">detecting…</span></p>
      <p class="warn" id="classnote" hidden></p>
    </header>
    <section class="drop" id="drop">
      <input type="file" id="file" accept="image/*" hidden>
      <button id="pick" type="button">Choose an image</button>
      <p class="hint">or drag a photo here</p>
    </section>
    <p id="status" class="status" role="status" aria-live="polite"></p>
    <section class="results" id="results" hidden>
      <div class="panel"><h2 id="t-s">YOLOv12-s</h2><p class="verdict" id="v-s" hidden></p><canvas id="cv-s"></canvas><ul id="d-s"></ul></div>
      <div class="panel"><h2 id="t-l">YOLOv12-l</h2><p class="verdict" id="v-l" hidden></p><canvas id="cv-l"></canvas><ul id="d-l"></ul></div>
    </section>
    <p class="verdict-note" id="verdict-note" hidden>"Overall" is a
      confidence-weighted majority vote across the boxes each model detected:
      the winning class's share of total detection confidence. It is a vote
      share, not a calibrated probability of disease.</p>
    <div class="table-wrap">
      <table class="metrics" id="metrics" hidden>
        <thead><tr><th>Model</th><th>Time</th><th>FPS</th><th>Detections</th><th>Params</th><th>Size</th></tr></thead>
        <tbody></tbody>
      </table>
    </div>`;
  return {
    root,
    els: {
      backend: root.querySelector('#backend'),
      classNote: root.querySelector('#classnote'),
      file: root.querySelector('#file'),
      pick: root.querySelector('#pick'),
      drop: root.querySelector('#drop'),
      status: root.querySelector('#status'),
      results: root.querySelector('#results'),
      metrics: root.querySelector('#metrics'),
      canvas: { s: root.querySelector('#cv-s'), l: root.querySelector('#cv-l') },
      list: { s: root.querySelector('#d-s'), l: root.querySelector('#d-l') },
      verdict: { s: root.querySelector('#v-s'), l: root.querySelector('#v-l') },
      verdictNote: root.querySelector('#verdict-note'),
    },
  };
}

/**
 * Run both models on one image, SEQUENTIALLY.
 * Concurrency would make them contend for the GPU and distort both timings.
 */
export async function runComparison(bitmap, handles, { onStage = () => {} } = {}) {
  const { data, params } = preprocessImage(bitmap);
  const results = {};

  for (const key of Object.keys(handles)) {
    const handle = handles[key];
    if (!handle) continue;
    onStage(`Running ${MODELS[key].name}…`);
    const timed = await runTimed(handle.session, data);
    results[key] = {
      ...timed,
      detections: decodeOutput(timed.output, timed.dims, params),
      spec: MODELS[key],
      backend: handle.backend,
    };
  }
  return results;
}

/**
 * What the YOLOv12-l panel should say when it has no result to show: a heading
 * over an empty canvas explains nothing. Returns null when l did produce a
 * result and the panel is filled normally.
 */
export function comparisonPlaceholder(results, comparisonNote = null) {
  if (results && results.l) return null;
  return comparisonNote
    ? `Comparison unavailable — ${comparisonNote}`
    : 'YOLOv12-l is still loading — it will run on this image once it is ready.';
}

export function renderResults(els, bitmap, results, comparisonNote = null) {
  const keys = ['s', 'l'].filter((k) => results[k]);
  if (keys.length === 0) return;          // nothing ran; leave the panels hidden

  const tbody = els.metrics.querySelector('tbody');
  tbody.innerHTML = '';
  let anyVerdict = false;
  for (const key of keys) {
    const r = results[key];
    drawDetections(els.canvas[key], bitmap, r.detections);
    const verdict = majorityVerdict(r.detections);
    els.verdict[key].textContent = verdict ? `Overall: ${verdictLabel(verdict)}` : '';
    els.verdict[key].style.borderLeftColor = verdict
      ? (CLASS_COLORS[verdict.className] ?? '') : '';
    els.verdict[key].hidden = !verdict;
    anyVerdict = anyVerdict || Boolean(verdict);
    els.list[key].innerHTML = r.detections.length
      ? r.detections.map(d => `<li>${d.className} — ${Math.round(d.score * 100)}%</li>`).join('')
      : '<li class="none">No disease detected</li>';
    const m = formatMetrics(r);
    tbody.insertAdjacentHTML('beforeend',
      `<tr><td>${r.spec.name}</td><td>${m.time}</td><td>${m.fps}</td>
       <td>${m.count}</td><td>${m.params}</td><td>${m.size}</td></tr>`);
  }
  const placeholder = comparisonPlaceholder(results, comparisonNote);
  if (placeholder) {
    els.list.l.innerHTML = `<li class="none">${placeholder}</li>`;
  }
  els.verdictNote.hidden = !anyVerdict;
  els.results.hidden = false;
  els.metrics.hidden = false;
}
