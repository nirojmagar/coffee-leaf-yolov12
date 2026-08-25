import * as ort from 'onnxruntime-web';
import { MODELS, CLASS_NAMES } from './constants.js';

// Served from public/ort/ (populated by scripts/copy-ort-assets.js at
// postinstall, and by Vite as static assets). Must be an absolute,
// same-origin path: a bare package specifier does not resolve against a
// module URL and 404s every .wasm file.
if (typeof window !== 'undefined') {
  // NOTE: works in the built output; Vite's dev server cannot serve ORT's
  // dynamically-imported .mjs from public/ — use `npm run dev:preview`.
  ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
}

/**
 * Cheap synchronous hint only. `navigator.gpu` existing does NOT mean a GPU
 * adapter can be obtained — Chrome with --disable-gpu, VMs, remote desktop and
 * many lab/projector machines expose the object and then hand back no adapter.
 * Use `probeBackend()` before deciding anything, and report the backend the
 * session actually got (see `loadModel`).
 */
export function detectBackend() {
  return (typeof navigator !== 'undefined' && navigator.gpu) ? 'webgpu' : 'wasm';
}

/**
 * Verified backend probe: asks for an actual adapter. Returns 'wasm' whenever
 * WebGPU cannot really be used, so the WASM path is chosen deliberately rather
 * than discovered by crashing (DESIGN_SPEC §9, row 1).
 */
export async function probeBackend() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return 'wasm';
  try {
    const adapter = await navigator.gpu.requestAdapter();
    return adapter ? 'webgpu' : 'wasm';
  } catch {
    return 'wasm';                        // requestAdapter can reject outright
  }
}

/**
 * Execution-provider list for ORT. Deliberately single-provider, even on the
 * WebGPU-preferred path: passing ['webgpu', 'wasm'] lets ORT silently retry
 * on WASM *inside* `InferenceSession.create` when the WebGPU provider fails
 * during its own initialisation (the adapter lost after our probe above
 * already succeeded, `requestDevice()` failing, etc.) — the call still
 * resolves, so the `catch` in `loadModel` never runs and the returned handle
 * keeps `backend: 'webgpu'` while the session actually runs on WASM. That is
 * exactly the misleading badge the fallback logic exists to prevent
 * (DESIGN_SPEC §7.5): an examiner comparing timings needs to trust that the
 * displayed backend is the one that ran. Passing ['webgpu'] alone makes a
 * WebGPU failure throw for real, so `loadModel`'s own catch/retry performs
 * the fallback and records `backend = 'wasm'` truthfully. Do not re-add
 * 'wasm' to this list — that would silently reintroduce the lying badge.
 */
export function executionProvidersFor(backend) {
  return backend === 'webgpu' ? ['webgpu'] : ['wasm'];
}

/** Fetch with real byte-level progress (HF serves Content-Length and ranges). */
export async function fetchWithProgress(url, expectedBytes, onProgress) {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Could not download the model (HTTP ${res.status} ${res.statusText || ''}).`.trim());
  }
  const declared = Number(res.headers.get('content-length'));
  const total = Number.isFinite(declared) && declared > 0 ? declared : (expectedBytes || 0);
  const reader = res.body.getReader();

  // Pre-allocate from content-length and write chunks straight in. Collecting
  // chunks and concatenating at the end holds the whole model twice at peak
  // (~212 MB for YOLOv12-l), which is close to mobile Safari's per-tab ceiling.
  // Falls back to accumulation when no length is declared — or when the
  // declared one turns out to be wrong.
  let out = declared > 0 ? new Uint8Array(declared) : null;
  const chunks = [];
  let received = 0;

  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (out && received + value.length <= out.length) {
      out.set(value, received);
    } else {
      if (out) {                                    // declared length was short
        chunks.push(out.subarray(0, received));
        out = null;
      }
      chunks.push(value);
    }
    received += value.length;
    if (total) onProgress(Math.min(received / total, 1));
  }
  onProgress(1);

  if (out) {
    // Exact fit is the normal case, and costs no extra copy at all.
    return received === out.length ? out.buffer : out.buffer.slice(0, received);
  }
  const joined = new Uint8Array(received);
  let off = 0;
  for (const c of chunks) { joined.set(c, off); off += c.length; }
  return joined.buffer;
}

// onnxruntime-web's InferenceSession exposes only run/release/inputNames/
// outputNames/inputMetadata/outputMetadata — there is no `.metadata`.
// Ultralytics embeds the class-name dict as an ONNX metadata_prop, which
// ORT does not surface on the session at all, so the only way to read it
// is from the raw model bytes we already downloaded. The dict is a
// Python-repr string — bare integer keys, single-quoted values, e.g.
// `{0: 'rust', 1: 'miner', ...}` — which is NOT valid JSON, and it lives
// near the end of the file, so only the tail is scanned (never decode a
// 106 MB file just to read a few dozen bytes of metadata).
const NAMES_TAIL_BYTES = 262144; // 256 KiB; observed metadata sits in the last ~64 KiB
const NAMES_DICT_RE = /\{\s*0:\s*'[^']*'(?:\s*,\s*\d+:\s*'[^']*')*\s*\}/;
const NAMES_PAIR_RE = /(\d+):\s*'([^']*)'/g;

/**
 * Fail loudly if the embedded class order is not what the app assumes.
 * A permuted order produces confidently mislabelled results with no error.
 * Takes the raw downloaded model bytes (see comment above for why).
 *
 * Returns TRUE when the order was found and verified, FALSE when the metadata
 * is missing or unreadable. Failing open is deliberate — some exports omit the
 * dict, and refusing to run would be worse — but a console warning alone lets
 * a re-export that relocates the metadata silently disarm the only guard
 * against mislabelling every detection. The caller surfaces the false case on
 * the page. A found-but-wrong order still throws.
 */
export function assertClassOrder(buffer) {
  const bytes = new Uint8Array(buffer);
  const start = Math.max(0, bytes.length - NAMES_TAIL_BYTES);
  const tail = new TextDecoder('latin1').decode(bytes.subarray(start));

  const dictMatch = tail.match(NAMES_DICT_RE);
  if (!dictMatch) {
    console.warn("Could not verify the model's class order: no names metadata found. Proceeding anyway.");
    return false;
  }

  let order;
  try {
    const pairs = [...dictMatch[0].matchAll(NAMES_PAIR_RE)]
      .map(([, idx, name]) => [Number(idx), name.toLowerCase()]);
    if (pairs.length === 0) throw new Error('no key/value pairs found');
    order = pairs.sort((a, b) => a[0] - b[0]).map(([, name]) => name);
  } catch (err) {
    console.warn(`Could not parse the model's class-order metadata (${err.message}). Proceeding anyway.`);
    return false;
  }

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
  return true;
}

export async function loadModel(key, { onProgress = () => {} } = {}) {
  const spec = MODELS[key];
  if (!spec) throw new Error(`Unknown model "${key}".`);

  const cacheName = 'coffee-leaf-models-v1';
  let buffer;
  if (typeof caches !== 'undefined') {
    const cache = await caches.open(cacheName);
    const hit = await cache.match(spec.url);
    if (hit) {
      onProgress(1);
      buffer = await hit.arrayBuffer();
    }
  }
  if (!buffer) {
    buffer = await fetchWithProgress(spec.url, spec.bytes, onProgress);
    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(cacheName);
        // No defensive copy: `new Response(buffer)` snapshots the bytes itself
        // and does not detach the ArrayBuffer, so buffer.slice(0) here was a
        // third 106 MB copy of YOLOv12-l for nothing.
        await cache.put(spec.url, new Response(buffer));
      } catch {
        // Quota exceeded — proceed uncached; reload will re-download.
      }
    }
  }

  // Check before spending time building a session on a model we'd reject.
  // Runs for both cache hits and fresh downloads — a cached model must not
  // bypass the class-order check.
  const classOrderVerified = assertClassOrder(buffer);

  // The badge must reflect what the session actually got, not a pre-flight
  // guess: once fallback works, a guess-sourced badge would misreport a WASM
  // run as WebGPU and make its timings look comparable when they are not
  // (DESIGN_SPEC §7.5). ORT exposes no "which execution provider did you pick"
  // accessor, so the truth is inferred — probe for a real adapter, then record
  // which creation attempt actually succeeded.
  const preferred = await probeBackend();
  let session;
  let backend = preferred;
  try {
    session = await ort.InferenceSession.create(buffer, {
      executionProviders: executionProvidersFor(preferred),
      graphOptimizationLevel: 'all',
    });
  } catch (err) {
    if (preferred !== 'webgpu') throw err;
    console.warn('WebGPU session creation failed; retrying on WebAssembly.', err);
    session = await ort.InferenceSession.create(buffer, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    backend = 'wasm';
  }

  return { session, backend, key, name: spec.name, classOrderVerified };
}
