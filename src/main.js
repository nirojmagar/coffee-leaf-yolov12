import { loadModel } from './modelLoader.js';
import {
  buildShell, runComparison, renderResults, backendLabel, classOrderNotice,
} from './ui.js';

const { els } = buildShell();
const handles = {};
let busy = false;
let lModelError = null;

// Settles (never rejects) when the YOLOv12-l load has finished, successfully
// or not. Detection waits on it — see handleFile.
let lLoadSettled = null;
let lLoadDone = false;

// Deliberately NOT set from a pre-flight guess: the badge sits next to the
// timings, and a WASM run mislabelled as WebGPU would make two incomparable
// numbers look comparable. It is filled in from the session that actually got
// created (DESIGN_SPEC §7.5).
els.backend.textContent = 'checking…';

/**
 * The class-order check fails open when a model's names metadata is missing or
 * unreadable (modelLoader.assertClassOrder). That is deliberate, but it must
 * not be invisible: without this notice a re-export could silently mislabel
 * every detection with nothing on the page to show for it.
 */
function refreshClassOrderNotice() {
  const note = classOrderNotice(handles);
  els.classNote.textContent = note ?? '';
  els.classNote.hidden = !note;
}

function say(msg, isError = false) {
  els.status.textContent = msg;
  els.status.classList.toggle('error', isError);
}

/**
 * Translate a thrown Error into user-facing text. Raw exception detail
 * (stack traces, backend/module internals) is not actionable for a user —
 * but it must not be lost, so it always goes to the console first.
 */
function friendly(err) {
  const raw = String(err?.message ?? err);
  console.error(err);                       // full detail stays in the console
  if (/backend|webgpu|wasm|dynamically imported/i.test(raw)) {
    return 'Your browser could not start the detection engine. Try the latest Chrome, Edge, or Safari.';
  }
  if (/fetch|network|Failed to load|HTTP/i.test(raw)) {
    return 'Could not download the model. Check your connection and reload.';
  }
  if (/class order|classes/i.test(raw)) {
    return 'The model file does not match what this app expects, so results would be unreliable.';
  }
  return raw;                               // already-friendly messages pass through
}

async function boot() {
  try {
    say('Loading YOLOv12-s… 0%');
    handles.s = await loadModel('s', {
      onProgress: (f) => say(`Loading YOLOv12-s… ${Math.round(f * 100)}%`),
    });
    els.backend.textContent = backendLabel(handles.s.backend);
    refreshClassOrderNotice();
    say('Ready — choose an image.');
    els.pick.disabled = false;
  } catch (err) {
    els.backend.textContent = 'unavailable';
    say(`Could not load YOLOv12-s: ${friendly(err)}`, true);
    return;
  }
  lLoadSettled = loadModel('l', { onProgress: (f) => say(lProgressMessage(f)) })
    .then((handle) => {
      handles.l = handle;
      refreshClassOrderNotice();
      if (!busy) say('Ready — both models loaded.');
    })
    .catch((err) => {
      // YOLOv12-s alone is still a usable demo (DESIGN_SPEC §9, last row), so
      // this never rejects — it records the reason and lets detection proceed.
      lModelError = friendly(err);
      if (!busy) say(`Ready — YOLOv12-s only. Comparison model unavailable: ${lModelError}`);
    })
    .finally(() => { lLoadDone = true; });
  await lLoadSettled;
}

function lProgressMessage(fraction) {
  const pct = Math.round(fraction * 100);
  if (!busy) return `Ready — choose an image. (Loading YOLOv12-l for comparison… ${pct}%)`;
  return pct >= 100
    ? 'Finishing model download… preparing YOLOv12-l'
    : `Finishing model download… ${pct}%`;
}

async function handleFile(file) {
  // busy was set but never tested: a second pick or drop during l's timed runs
  // started a concurrent runComparison over the same sessions, corrupting both
  // sets of timings. Say so rather than swallowing the click.
  if (busy) {
    say('Already running a detection — one moment.');
    return;
  }
  if (!handles.s) {
    say('Still loading the model — try again in a moment.');
    return;
  }
  if (!file || !file.type.startsWith('image/')) {
    say('That file is not an image. Please choose a JPG or PNG.', true);
    return;
  }
  busy = true;
  try {
    // DESIGN_SPEC §8 deliberately opens uploads as soon as YOLOv12-s is ready,
    // so a keen user can upload while YOLOv12-l is still arriving. Timing a run
    // against that — a 106 MB download plus a 26 M-parameter session build on
    // the same thread and GPU — inflates the YOLOv12-s median, which is the one
    // number the whole comparison rests on. So wait for loading to go quiet
    // first; the upload is accepted either way, the result just arrives after.
    if (lLoadSettled && !lLoadDone) {
      say('Finishing model download…');
      await lLoadSettled;
    }
    say('Decoding image…');
    const bitmap = await createImageBitmap(file);
    const results = await runComparison(bitmap, handles, { onStage: say });
    renderResults(els, bitmap, results, lModelError);
    say('Done.');
  } catch (err) {
    say(`Something went wrong: ${friendly(err)}`, true);
  } finally {
    busy = false;
  }
}

els.pick.disabled = true;
els.pick.addEventListener('click', () => els.file.click());
els.file.addEventListener('change', (e) => {
  const file = e.target.files[0];
  // Reset the input BEFORE handling: without this, picking the same file again
  // fires no change event and the button looks broken — and re-running one
  // image to show the timings are stable is a natural thing to do in a demo.
  e.target.value = '';
  handleFile(file);
});
els.drop.addEventListener('dragover', (e) => { e.preventDefault(); els.drop.classList.add('over'); });
els.drop.addEventListener('dragleave', () => els.drop.classList.remove('over'));
els.drop.addEventListener('drop', (e) => {
  e.preventDefault();
  els.drop.classList.remove('over');
  handleFile(e.dataTransfer.files[0]);
});

boot();

// Cache name must match SHELL_PREFIX + version in public/sw.js.
const SHELL_CACHE = 'coffee-leaf-shell-v1';

if ('serviceWorker' in navigator && window.isSecureContext) {
  window.addEventListener('load', async () => {
    try {
      await navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`);
      // A page's own service worker cannot intercept the navigation that
      // registered it, so the hashed entry bundle is absent from the cache
      // after a first visit — going offline then yields a blank page. The
      // page knows its own asset URLs, so precache them here.
      const assets = [
        location.href,
        ...[...document.querySelectorAll('script[src]')].map((e) => e.src),
        ...[...document.querySelectorAll('link[rel="stylesheet"][href]')].map((e) => e.href),
      ].filter((u) => new URL(u, location.href).origin === location.origin);
      const cache = await caches.open(SHELL_CACHE);
      await cache.addAll([...new Set(assets)]);
    } catch (err) {
      console.warn('Offline support unavailable:', err);   // never block the app
    }
  });
}
