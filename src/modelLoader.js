import * as ort from 'onnxruntime-web';
import { MODELS, CLASS_NAMES } from './constants.js';

// Served from public/ort/ (populated by scripts/copy-ort-assets.js at
// postinstall, and by Vite as static assets). Must be an absolute,
// same-origin path: a bare package specifier does not resolve against a
// module URL and 404s every .wasm file.
if (typeof window !== 'undefined') {
  ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
}

export function detectBackend() {
  return (typeof navigator !== 'undefined' && navigator.gpu) ? 'webgpu' : 'wasm';
}

/** Fetch with real byte-level progress (HF serves Content-Length and ranges). */
export async function fetchWithProgress(url, expectedBytes, onProgress) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Could not download the model (HTTP ${res.status} ${res.statusText || ''}).`.trim());
  }
  const total = Number(res.headers.get('content-length')) || expectedBytes || 0;
  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (total) onProgress(Math.min(received / total, 1));
  }
  onProgress(1);

  const out = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out.buffer;
}

/**
 * Fail loudly if the embedded class order is not what the app assumes.
 * A permuted order produces confidently mislabelled results with no error.
 */
export function assertClassOrder(session) {
  const rawNames = session?.metadata?.names;
  if (!rawNames) return;                       // nothing to check against

  let parsed;
  try {
    parsed = typeof rawNames === 'string' ? JSON.parse(rawNames.replace(/'/g, '"')) : rawNames;
  } catch {
    return;
  }

  const order = Object.keys(parsed)
    .sort((a, b) => Number(a) - Number(b))
    .map((k) => String(parsed[k]).toLowerCase());

  if (order.length !== CLASS_NAMES.length) {
    throw new Error(
      `Model has ${order.length} classes but the app expects ${CLASS_NAMES.length} (${CLASS_NAMES.join(', ')}).`
    );
  }
  const mismatch = order.some((n, i) => n !== CLASS_NAMES[i]);
  if (mismatch) {
    throw new Error(
      `Model class order [${order.join(', ')}] does not match the expected class order [${CLASS_NAMES.join(', ')}]. Refusing to run — results would be mislabelled.`
    );
  }
}

export async function loadModel(key, { onProgress = () => {} } = {}) {
  const spec = MODELS[key];
  if (!spec) throw new Error(`Unknown model "${key}".`);

  const backend = detectBackend();
  const buffer = await fetchWithProgress(spec.url, spec.bytes, onProgress);

  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: [backend],
    graphOptimizationLevel: 'all',
  });

  assertClassOrder(session);
  return { session, backend, key, name: spec.name };
}
