import { MODELS } from './constants.js';
import { loadModel, detectBackend } from './modelLoader.js';
import { buildShell, runComparison, renderResults } from './ui.js';

const { els } = buildShell();
const handles = {};
let busy = false;

els.backend.textContent = detectBackend() === 'webgpu'
  ? 'WebGPU (fast)'
  : 'WebAssembly (slower — this browser has no WebGPU)';

function say(msg, isError = false) {
  els.status.textContent = msg;
  els.status.classList.toggle('error', isError);
}

async function boot() {
  try {
    say('Loading YOLOv12-s… 0%');
    handles.s = await loadModel('s', {
      onProgress: (f) => say(`Loading YOLOv12-s… ${Math.round(f * 100)}%`),
    });
    say('Ready — choose an image.');
    els.pick.disabled = false;
  } catch (err) {
    say(`Could not load YOLOv12-s: ${err.message}`, true);
    return;
  }
  try {
    handles.l = await loadModel('l', {
      onProgress: (f) => {
        if (!busy) say(`Ready — choose an image. (Loading YOLOv12-l for comparison… ${Math.round(f * 100)}%)`);
      },
    });
    if (!busy) say('Ready — both models loaded.');
  } catch (err) {
    if (!busy) say(`Ready — YOLOv12-s only. Comparison model unavailable: ${err.message}`);
  }
}

async function handleFile(file) {
  if (!file || !file.type.startsWith('image/')) {
    say('That file is not an image. Please choose a JPG or PNG.', true);
    return;
  }
  busy = true;
  try {
    say('Decoding image…');
    const bitmap = await createImageBitmap(file);
    const results = await runComparison(bitmap, handles, { onStage: say });
    renderResults(els, bitmap, results);
    say('Done.');
  } catch (err) {
    say(`Something went wrong: ${err.message}`, true);
  } finally {
    busy = false;
  }
}

els.pick.disabled = true;
els.pick.addEventListener('click', () => els.file.click());
els.file.addEventListener('change', (e) => handleFile(e.target.files[0]));
els.drop.addEventListener('dragover', (e) => { e.preventDefault(); els.drop.classList.add('over'); });
els.drop.addEventListener('dragleave', () => els.drop.classList.remove('over'));
els.drop.addEventListener('drop', (e) => {
  e.preventDefault();
  els.drop.classList.remove('over');
  handleFile(e.dataTransfer.files[0]);
});

boot();
