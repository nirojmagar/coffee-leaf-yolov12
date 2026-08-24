# Demo App — Environment Setup Requirements

Everything needed to build, run, and deploy the coffee leaf disease detection
demo. Written 2026-08-23.

**Legend:** [V] verified working on this machine · [ ] not yet verified

There are **three separate environments**. Only the first two are needed to
develop; the third is deployment.

| # | Environment | Purpose | Needed |
|---|---|---|---|
| A | Model export (Python) | `.pt` -> `.onnx`, **one-time** | Once, then discardable |
| B | Web app (Node) | Build and run the app | Throughout development |
| C | Static hosting | Serve the app publicly | At deployment |

---

## 0. Host machine

| Requirement | This machine | Notes |
|---|---|---|
| OS | [V] macOS 26.2 (Darwin 25.2.0) | Linux/Windows fine; commands below are macOS |
| Architecture | [V] arm64 (Apple M2 Pro) | |
| **Free disk** | **>= 5 GB** | Export venv alone is ~2.3 GB |
| RAM | 8 GB+ | |
| GPU | Any WebGPU-capable | Needed to *test* the fast path |

> **Disk warning.** This machine hit 100% full (506 MB free) during the initial
> probe and blocked a dependency install. Currently ~18 GB free. Keep headroom.
> Reclaimable if needed: Chrome cache (~12 GB), `xcrun simctl delete unavailable`
> (~1.1 GB). **Do not** delete `~/Library/Developer/Xcode/Archives` — those hold
> dSYMs for shipped builds.

---

## A. Model export environment (Python) — one-time

Converts trained PyTorch weights to ONNX. Discardable once the `.onnx` files
exist; only needed again to re-export.

### A.1 Prerequisites

| Requirement | Version | Status |
|---|---|---|
| Python | 3.12.8 | [V] |
| venv | stdlib | [V] |
| Disk | ~2.3 GB for the venv | [V] |

### A.2 Create the environment

```bash
python3 -m venv export-venv
./export-venv/bin/pip install --upgrade pip
./export-venv/bin/pip install ultralytics onnx onnxslim onnxruntime
```

### A.3 Verified package versions

Installed transitively by the command above; recorded for reproducibility.

| Package | Version | Notes |
|---|---|---|
| `ultralytics` | 8.4.126 | [V] export. Training used **8.4.96** — both work |
| `torch` | 2.13.0 | [V] CPU build is sufficient for export |
| `torchvision` | 0.28.0 | [V] |
| `onnx` | 1.22.0 | [V] |
| `onnxslim` | 0.1.96 | [V] graph simplification |
| `onnxruntime` | 1.29.0 | [V] verification only |
| `numpy` | 2.5.2 | [V] |
| `opencv-python` | 5.0.0.93 | [V] pulled in by ultralytics |

> **Do NOT install TensorFlow / onnx2tf.** TFLite export is broken for YOLOv12
> (see `DECISION_LOG.md` D-002). It costs ~1.5 GB and cannot succeed.

### A.4 Source weights (must exist before export)

Relative to the thesis root:

| File | Size | Purpose |
|---|---|---|
| `Code/notebooks_kaggle/NB02-results/checkpoints/yolov12s_best.pt` | 18.9 MB | **Primary** |
| `Code/notebooks_kaggle/NB02-results/checkpoints/yolov12l_best.pt` | 51 MB | Comparison (only if OQ-2 = yes) |

Class index order is **fixed by training** and must be mirrored exactly in the
web app:

```
0 rust · 1 miner · 2 phoma · 3 cercospora · 4 healthy
```

### A.5 Export command [V]

> **Preferred: run this on Kaggle instead.** The weights are already there, it
> costs no local disk, and it can push straight to Hugging Face. Use
> `Code/demo-app/export_onnx_kaggle.py`. The local venv in A.2 is only needed
> if you want to export offline.


```python
from ultralytics import YOLO
YOLO('yolov12s_best.pt').export(
    format='onnx', imgsz=640, simplify=True, opset=13
)
```

**Expected output**

| Property | Value |
|---|---|
| File | `yolov12s_best.onnx`, **37.3 MB** |
| Output tensor | `(1, 9, 8400)` = 4 box coords + 5 class scores |
| Batch | **static, 1** — one image per `run()` call |
| Accuracy | Bit-faithful to `.pt` (21/21 detections, identical confidences) |

`yolov12l_best.pt` exports the same way -> **105.9 MB**.

> **Do not quantize to int8.** It corrupts output under WebGPU and is slower
> under WASM. See `DECISION_LOG.md` D-005.

### A.5b Kaggle gotcha — read-only input [V] *(hit and fixed 2026-08-24)*

Ultralytics writes the `.onnx` **next to the source `.pt`**. On Kaggle the
attached inputs live under `/kaggle/input`, which is **read-only**, so exporting
directly from an attached notebook output fails:

```
OSError: [Errno 30] Read-only file system:
  '/kaggle/input/notebooks/<user>/<nb>/checkpoints/yolov12s_best.onnx'
```

Note the failure happens at the very **last** step — the model loads, the graph
traces, and only the file write fails. The log looks like a successful export
right up until it isn't.

**Fix:** copy each `.pt` into `/kaggle/working` first and export from there.
`export_onnx_kaggle.py` does this; the relevant lines are:

```python
work_pt = Path('/kaggle/working/weights') / name
shutil.copy2(pt, work_pt)          # /kaggle/input is read-only
m = YOLO(str(work_pt))
src = Path(m.export(format='onnx', imgsz=640, simplify=True, opset=13))
```

Costs ~70 MB of `/kaggle/working` for both checkpoints. The limit is ~20 GB.

### A.6 Verify the export [V]

```python
from ultralytics import YOLO
m = YOLO('yolov12s_best.onnx')
r = m.predict('test.jpg', conf=0.25, iou=0.45)[0]
print(len(r.boxes), m.names)
```

Must match the `.pt` result on the same image.

---

## B. Web application environment (Node)

### B.1 Prerequisites

| Requirement | Version | Status |
|---|---|---|
| Node.js | v20.19.4 | [V] (via nvm) |
| npm | bundled | [V] |
| Static dev server | `python3 -m http.server` or Vite | [V] http.server |

### B.2 Runtime dependency

| Package | Version | Status |
|---|---|---|
| `onnxruntime-web` | **1.27.0** | [V] both backends working |

```bash
npm install onnxruntime-web
```

### B.3 Critical configuration gotcha [V]

`ort.env.wasm.wasmPaths` resolves **relative to the ORT module**, not the page.
A relative path silently doubles the prefix and 404s. Use an absolute path:

```js
// WRONG - resolves to /node_modules/.../dist/node_modules/.../dist/
ort.env.wasm.wasmPaths = './node_modules/onnxruntime-web/dist/';

// CORRECT
ort.env.wasm.wasmPaths = '/node_modules/onnxruntime-web/dist/';
```

### B.4 Pipeline the app must implement

ONNX Runtime gives raw tensors only. Everything below is **hand-written** and
must match Ultralytics semantics exactly — verified correct in the probe:

1. **Letterbox** to 640x640 — preserve aspect ratio, pad with RGB `(114,114,114)`, centre the image
2. **Normalise** to `[0,1]`, convert HWC -> CHW, `Float32Array` shaped `[1,3,640,640]`
3. **Inference** — single image per call (batch is static 1)
4. **Decode** `(1,9,8400)` — rows 0-3 are `cx,cy,w,h`; rows 4-8 are class scores
5. **Confidence filter** — default `0.25`
6. **NMS** — IoU `0.45`, **per class**
7. **Un-letterbox** — map boxes back to original image coordinates

### B.5 Build tool

Vite recommended for bundling and dev server. **[ ] Not yet chosen or verified.**
The probe used a plain static server with ES modules, which also works.

---

## C. Browser requirements

| Backend | Requirement | Measured | Status |
|---|---|---|---|
| **WebGPU** (primary) | Chrome/Edge 113+, Safari 26+ | **38 ms / 26.6 FPS** | [V] |
| **WASM** (fallback) | Any modern browser | 599 ms / 1.7 FPS | [V] |

The app must **feature-detect** and fall back:

```js
const ep = navigator.gpu ? 'webgpu' : 'wasm';
```

**Multi-threaded WASM** additionally needs cross-origin isolation
(`COOP: same-origin` + `COEP: require-corp`). This affects the fallback path
only — **WebGPU does not need it**. Impact not yet measured. [ ]

---

## D. Hosting requirements — **DECIDED**

Two hosts, split by file size (D-009, D-010).

### D.1 App bundle -> GitHub Pages

| Requirement | Value | Status |
|---|---|---|
| GitHub account | **`nirojmagar`** | [V] verified live — 27 public repos |
| Public repo with Pages enabled | `nirojmagar/coffee-leaf-yolov12` | [V] created, empty |
| Per-file limit | 100 MB (1 GB site) | app bundle is ~200 KB |
| Custom headers | **not supported** | affects WASM fallback only |

> **Do not commit the `.onnx` files.** `yolov12l.onnx` is 105.9 MB and GitHub
> rejects any file over 100 MB — the push will fail outright.

### D.2 Model files -> Hugging Face Hub

| Requirement | Value | Status |
|---|---|---|
| Hugging Face account | **`niroj-ebpearls`** | [V] verified live — 0 models so far |
| Public **model** repo | `niroj-ebpearls/coffee-leaf-yolov12` | [V] **live** |
| Files | `yolov12s.onnx` (37.27 MB), `yolov12l.onnx` (105.85 MB) | [V] **uploaded + verified** |
| Upload method | `export_onnx_kaggle.py` cell 5, from Kaggle | [V] done 2026-08-24 |

**Cross-origin serving verified 2026-08-23** against a real HF LFS file:

| Step | Observed |
|---|---|
| `resolve/main/...` 302 | `access-control-allow-origin:` echoes the requesting origin |
| CDN 200 | `access-control-allow-origin: *` |
| `Range: bytes=0-1023` | **206** — chunked / resumable download works |

Fetch URL pattern:

```
https://huggingface.co/niroj-ebpearls/coffee-leaf-yolov12/resolve/main/yolov12s.onnx
```

### D.3 Both hosts

- HTTPS is mandatory — WebGPU and service workers require a secure context
- Serve `.onnx` as `application/octet-stream`
- Long-lived caching on the model files; they are the bulk of the payload

## E. Setup verification checklist

Work top to bottom; each step depends on the last.

- [ ] Disk has >= 5 GB free (`df -h /System/Volumes/Data`)
- [ ] `python3 --version` -> 3.12.x
- [ ] Export venv created; `ultralytics` imports
- [x] `yolov12s_best.pt` present and loads; reports **9,232,815** params
- [x] Class names print as `rust, miner, phoma, cercospora, healthy`
- [x] ONNX export produces a **37.3 MB** file with output dims `(1,9,8400)`
- [ ] ONNX detections match `.pt` on the same test image
- [ ] `node --version` -> v20.x
- [ ] `onnxruntime-web@1.27.0` installed
- [ ] `wasmPaths` set to an **absolute** path
- [ ] Page loads model under **WASM** without error
- [ ] Page loads model under **WebGPU** without error
- [ ] Browser detections match Python ground truth
- [ ] GitHub repo created, Pages enabled, app bundle deploys
- [x] HF model repo created; both `.onnx` files uploaded and publicly readable
- [ ] Model fetches succeed from the deployed `github.io` origin (CORS)
- [ ] `.onnx` files are **absent** from the GitHub repo

---

## F. Known constraints

1. **No TFLite** — broken upstream for YOLOv12 (D-002)
2. **No int8** — corrupts WebGPU output, slower on WASM (D-005)
3. **Static batch size 1** — one image per inference call
4. **~143 MB total download** (37.3 + 105.9) — first visit only, then cached.
   `yolov12l.onnx` exceeds GitHub's 100 MB per-file limit, which is why models
   live on HF Hub (D-010)
5. **Class order is load-bearing** — mismatched indices silently mislabel
   every disease
6. **Phone performance unmeasured** — 26.6 FPS is desktop M2 Pro (OQ-4)

---

## G. Not required

Listed to prevent wasted setup:

- **Flutter / Dart** — installed at `~/Developer/flutter` (4.3 GB) but unused under D-001
- **Xcode / iOS simulators** — not needed for a web app
- **TensorFlow, onnx2tf, tflite** — cannot work (D-002)
- **CUDA / GPU torch** — export runs on CPU in seconds
- **Roboflow account** — only if a hosted-API exhibit is added (OQ-5).
  *(A Hugging Face account **is** required — see D.2 — but only for file hosting, not inference.)*
- **Any backend server, database, or API key**
