# Demo App — Design Specification

**Version:** 1.0 · **Date:** 2026-08-23 · **Status:** awaiting user review
**Decisions this implements:** D-001 .. D-010 (see `DECISION_LOG.md`)

---

## 1. Purpose

A browser-based demonstration of the thesis *Comparative Analysis of YOLOv12
Model for Coffee Leaf Disease Detection (S vs L)*.

It must do two things:

1. **Show the model works.** Upload a coffee leaf photo, get labelled bounding
   boxes for the five trained classes.
2. **Show the thesis conclusion.** Run YOLOv12-s and YOLOv12-l on the same
   image and display both results and both timings, so the examiner sees s win
   on speed *and* accuracy on an image of their own choosing.

Inference runs **entirely in the viewer's browser**. This is not an
implementation convenience — it is what makes the demo evidence *for* the
"optimal edge model" claim rather than a contradiction of it (D-003).

---

## 2. Scope

### In scope
- Single-image upload (drag-drop or file picker)
- Client-side inference, YOLOv12-s **and** YOLOv12-l
- Bounding boxes with class label and confidence
- Per-model inference timing, honestly measured (§7)
- Progressive load with real progress; offline after first visit
- WebGPU primary, WASM fallback with the active backend shown

### Out of scope (deliberate)
Live camera (D-007) · any server or API · user accounts · storing or uploading
images anywhere · a database · training or fine-tuning in-browser · mobile app
packaging (D-001).

---

## 3. Architecture

```
┌────────────────────────┐     ┌──────────────────────────────┐
│  GitHub Pages          │     │  Hugging Face Hub            │
│  nirojmagar.github.io  │     │  niroj-ebpearls/             │
│    /coffee-leaf-       │     │    coffee-leaf-yolov12       │
│     detection          │     │                              │
│                        │     │                              │
│  index.html            │     │  yolov12s.onnx    37.3 MB    │
│  app bundle  ~200 KB   │     │  yolov12l.onnx   105.9 MB    │
└───────────┬────────────┘     └───────────────┬──────────────┘
            │                                  │
            └──────────────┬───────────────────┘
                           ▼
                  ┌──────────────────┐
                  │  Viewer browser  │
                  │  ONNX Runtime Web│
                  │  WebGPU / WASM   │
                  └──────────────────┘
```

**Why models are off-repo.** GitHub rejects files over 100 MB; `yolov12l.onnx`
is 105.9 MB and cannot be committed. HF Hub was verified to serve both models
cross-origin to a `github.io` page — the redirect echoes the requesting origin,
the CDN returns `access-control-allow-origin: *`, and range requests return 206
(D-010).

---

## 4. Repository layout

```
demo-app/
├── docs/                    # README, DECISION_LOG, ENVIRONMENT_SETUP, this file
├── index.html               # Vite entry point — at the root, not in public/
├── src/
│   ├── main.js              # entry, wiring
│   ├── constants.js         # class order, thresholds, model URLs
│   ├── modelLoader.js
│   ├── preprocess.js
│   ├── geometry.js          # letterbox params + inverse map (was postprocess)
│   ├── infer.js
│   ├── decode.js            # tensor decode + per-class NMS (was postprocess)
│   ├── renderer.js
│   └── ui.js
├── test/
│   ├── golden.test.js       # §11 regression case
│   └── fixtures/
│       ├── letang_101.jpg
│       └── letang_101.expected.json
├── public/
│   ├── ort/                 # ONNX Runtime .wasm/.mjs, copied at postinstall
│   └── sw.js                # offline caching
├── scripts/copy-ort-assets.js
└── package.json
```

---

## 5. Components

Each unit has one purpose, a stated interface, and is testable alone.

### 5.1 `modelLoader`
```
loadModel(name: 's'|'l', onProgress: (fraction) => void) → Promise<Session>
detectBackend() → 'webgpu' | 'wasm'
```
- Selects execution provider via `navigator.gpu` feature detection
- Fetches from HF Hub using range requests so progress is real, not a spinner
- Stores the response in the Cache API, keyed by model version
- **Must** set `ort.env.wasm.wasmPaths` to an **absolute** path — a relative
  path silently doubles the prefix and 404s (`ENVIRONMENT_SETUP.md` §B.3)

### 5.2 `preprocess`
```
letterbox(image: ImageBitmap) → { tensor: Float32Array[1,3,640,640], meta }
```
- Scale by `min(640/w, 640/h)`, preserving aspect ratio
- Pad to 640×640 with RGB `(114,114,114)`, image centred
- Normalise to `[0,1]`, convert HWC → CHW
- `meta` carries `{ scale, padX, padY, origW, origH }` for §5.4's inverse map
- Downscale very large photos before letterboxing

### 5.3 `infer`
```
run(session, tensor) → Promise<{ output: Tensor, ms: number }>
```
- One image per call — the exported graph has **static batch size 1**
- Timing methodology is specified in §7 and is not optional

### 5.4 `decode` (+ `geometry`)
Split in two at implementation: `geometry.js` holds the letterbox parameters
and their inverse, `decode.js` the tensor decode and NMS.
```
decode(output, meta, conf=0.25, iou=0.45) → Detection[]
```
Output tensor is `(1, 9, 8400)`:
- rows `0..3` → `cx, cy, w, h`
- rows `4..8` → class scores, in **this fixed order**:

```
0 rust · 1 miner · 2 phoma · 3 cercospora · 4 healthy
```

> This order is fixed by training. Getting it wrong silently mislabels every
> disease — the app still "works", but every result is a lie. Assert it against
> the ONNX metadata at load time.

Steps: per-anchor argmax → confidence filter → **per-class** NMS at IoU 0.45 →
invert letterbox back to original image coordinates.

> NMS runs in 640-space, **before** the inverse map, as Ultralytics does. The
> uniform scale preserves IoU; the clamp at the end does not, so clamping first
> inflates the IoU of boxes at the frame edge and suppresses detections the
> Python reference keeps.

### 5.5 `renderer`
```
draw(canvas, image, detections) → void
```
Boxes on a canvas overlay, one stable colour per class, label reading
`class conf%`. Legible on a projector: high contrast, no hairline strokes.

### 5.6 `ui`
Upload affordance, side-by-side result panels, metrics table, backend badge,
progress and error states.

---

## 6. Data flow

```
file → ImageBitmap → letterbox → tensor
                                   │
                    ┌──────────────┴──────────────┐
                    ▼ (sequential — see §7)       ▼
              YOLOv12-s session             YOLOv12-l session
                    │                             │
                 decode+NMS                   decode+NMS
                    │                             │
                    └──────────────┬──────────────┘
                                   ▼
                    two canvases + metrics table
```

---

## 7. Timing methodology

The timing comparison is the thesis contribution, so it is measured
deliberately rather than incidentally.

1. **Sequential, never concurrent.** Running both models at once makes them
   contend for the same GPU and distorts both numbers.
2. **Warm up before timing.** One untimed inference per session first. A cold
   first run includes shader compilation and allocation, which would make
   YOLOv12-l look worse than it is — flattering to the thesis conclusion, and
   therefore exactly the bias to avoid.
3. **Report median of N=5** timed runs, not a single sample.
4. **Time inference only** — preprocessing and NMS excluded, matching how the
   thesis reports FPS.
5. **Display the active backend** next to the numbers. A WASM figure and a
   WebGPU figure are not comparable and must not appear to be.

**Reference measurements** (Apple M2 Pro, ONNX Runtime Web 1.27.0):

| Backend | Model | Inference | FPS |
|---|---|---|---|
| WebGPU | YOLOv12-s | 38 ms | 26.6 |
| WASM | YOLOv12-s | 599 ms | 1.7 |

YOLOv12-l in-browser is **not yet measured**; expect roughly 3x slower than s,
by analogy with the CPU result (99.9 ms vs 340.9 ms).

---

## 8. Load and caching

1. On load, fetch **YOLOv12-s first** (37.3 MB) and enable upload as soon as it
   is ready — the user gets a result without waiting for 143 MB
2. Fetch **YOLOv12-l in the background**; reveal the comparison panel when ready
3. Cache both via the Cache API, keyed by version
4. A service worker caches the app shell, so a second visit works **fully
   offline** — this is the field-usability claim in practice

---

## 9. Error handling

| Condition | Behaviour |
|---|---|
| No WebGPU | Fall back to WASM; badge explains the slower timings |
| Model fetch fails | Retry with backoff; explicit message, never a silent hang |
| Cache write fails (quota) | Proceed uncached; warn that reload will re-download |
| Non-image / corrupt file | Reject before inference with a clear reason |
| Very large image | Downscale before letterboxing |
| Class count ≠ 5 in metadata | **Fail loudly at load.** Never guess a mapping |
| YOLOv12-l unavailable | s still fully usable; comparison panel shows why |

---

## 10. UI layout

Single page, three regions:

1. **Header** — title, one-line explanation that inference is local, backend badge
2. **Upload** — drop zone; a bundled sample image so the demo works with no file
3. **Results** — two panels side by side (s left, l right), each with the
   annotated image, detection list, and inference time; beneath them a metrics
   table of time, FPS, detection count, parameters, and model size

Stacks vertically on narrow screens.

---

## 11. Testing

### The golden case
Verified during the probe, and the reference this app is held to:

| Input | Expected |
|---|---|
| `test/fixtures/letang_101.jpg` (512x512, 20 019 bytes) | **21 detections, all `miner`** |
| Top-5 confidences | `[0.63, 0.58, 0.55, 0.52, 0.51]` ±0.03 |

**Tolerance is ±0.03, in both the spec and `letang_101.expected.json`.**
PyTorch↔ONNX parity measured 0.01 and browser↔Python measured 0.01 during the
probe; 0.03 is the margin over both. The two used to disagree — ±0.02 here,
0.03 in the fixture — which made "within tolerance" mean different things
depending on which one you read.

#### The real end-to-end gate is manual
ONNX Runtime Web targets browsers and cannot run in the Node test suite, and a
headless-browser runner is out of scope. So the check that actually verifies
preprocessing end to end is performed by hand:

> `npm run dev:preview`, upload `test/fixtures/letang_101.jpg`, confirm
> YOLOv12-s reports **21 detections, all `miner`, top confidence ≈0.62**.

**If that drifts, preprocessing or NMS is wrong.** Run it before every release.

#### What `test/golden.test.js` does and does not cover
It covers: the fixture is the image the ground truth came from (byte size,
JPEG magic, and the dimensions in the file's own SOF header); the letterbox
geometry that follows from it (512→640 is scale 1.25, zero padding); and that
`decode` + per-class NMS reproduce the *shape* of the ground truth — 21
detections, all `miner`, top-5 within tolerance — from a **synthesised**
tensor.

It does **not** run a model, decode the fixture's pixels, or call
`imageDataToTensor`. A channel swap in `imageDataToTensor` or a sign error in
`padX` would leave it green. It is a decode/NMS regression test with a
verified fixture, not an end-to-end one — the manual check above is that.

### Unit tests
- `geometry` — letterbox geometry: aspect preserved, correct padding, centring
- `preprocess` — CHW channel layout, [0,1] normalisation, absurd-dimension guard
- `decode` — decode indices, per-class NMS suppression, NMS-before-clamp
  ordering, coordinate inversion
- `modelLoader` — adapter-verified backend probe, execution-provider list,
  progress accumulates to 1.0, class-order assertion and its fail-open flag

### Manual checks
WebGPU path · WASM path (WebGPU disabled) · offline reload · narrow viewport ·
the golden case above · upload during model load · re-picking the same file.

---

## 12. Acceptance criteria

- [ ] Upload a coffee leaf image and see labelled boxes from YOLOv12-s
- [ ] YOLOv12-l runs on the same image; both results shown side by side
- [ ] Golden test passes within tolerance
- [ ] Metrics table shows time, FPS, detection count, params, model size
- [ ] Active backend visible; WASM fallback works with WebGPU disabled
- [ ] Second visit works offline
- [ ] Usable on a phone browser
- [ ] Deployed and reachable at a public URL
- [ ] No server, API key, or account needed to view

---

## 13. Open items

| ID | Item | Blocking? |
|---|---|---|
| OQ-4 | Real FPS on a mid-range Android phone | No — measure once deployed |
| ~~—~~ | ~~Usernames to fill in~~ | **CLOSED** — see §14 |
| — | Build tool: Vite vs plain ES modules | No — decide at implementation |
| — | YOLOv12-l in-browser timing | No — measure once running |

---

## 14. Deployment identities

Confirmed by the user and verified live on 2026-08-24.

| Field | Value | Verified |
|---|---|---|
| GitHub user | `nirojmagar` | HTTP 200 — "Niroj Magar", 27 public repos |
| Hugging Face user | `niroj-ebpearls` | HTTP 200 — "Niroj Magar", 0 models (repo yet to be created) |
| App repo | `nirojmagar/coffee-leaf-yolov12` | **created 2026-08-24** — public, empty |
| Model repo | `niroj-ebpearls/coffee-leaf-yolov12` | to create |

**Resulting URLs**

```
App    https://nirojmagar.github.io/coffee-leaf-yolov12/

Models https://huggingface.co/niroj-ebpearls/coffee-leaf-yolov12/resolve/main/yolov12s.onnx
       https://huggingface.co/niroj-ebpearls/coffee-leaf-yolov12/resolve/main/yolov12l.onnx
```

> The app repo and the model repo share the name `coffee-leaf-yolov12` on their
> respective platforms. That is intentional and unambiguous — one is
> `github.com/...`, the other `huggingface.co/...`.
>
> **Export procedure:** `Code/demo-app/export_onnx_kaggle.py` runs the export on
> Kaggle, verifies the ONNX against the `.pt`, and pushes straight to Hugging
> Face — no large files touch the local machine.

