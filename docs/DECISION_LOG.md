# Demo App — Decision Log

Running record of every decision, its rationale, and the evidence behind it.
Append new entries; do not rewrite history. When a decision is reversed, mark
the original **SUPERSEDED** and add a new entry explaining why.

- **Project:** Comparative Analysis of YOLOv12 (S vs L) for Coffee Leaf Disease Detection — MCA-IV, Niroj Magar
- **Purpose of demo app:** Demonstrate the thesis output; substantiate the "optimal edge model" claim
- **Started:** 2026-08-23
- **Status:** Design phase — **no application code written yet**

---

## Goal (as stated by user, 2026-08-23)

> "I would claim field usability but if not I would simply write down a note
> that limits its usability even though the aim was to do so."

**Interpretation:** field usability is the target. It is only to be downgraded
to a documented limitation if it proves technically unreachable. As of
D-003/D-004 below, it is reachable — the fallback note is not needed.

---

## Model under demonstration

| Property | Value |
|---|---|
| Primary model | `yolov12s_best.pt` (18.9 MB) |
| Comparison model | `yolov12l_best.pt` (51 MB) |
| Parameters (s) | 9,232,815 — matches thesis figure of 9.23 M |
| Input | 640 x 640 |
| Classes (**index order matters**) | `0 rust`, `1 miner`, `2 phoma`, `3 cercospora`, `4 healthy` |
| Trained with | `ultralytics==8.4.96`, `torch==2.10.0+cu128` (Kaggle) |
| Thesis headline | s beats l: mAP50 0.702 vs 0.682; 44.4 vs 28.9 FPS (T4) |

---

## Decisions

### D-001 — Demo platform: **web app**, not Flutter
**Date:** 2026-08-23 · **Status:** ACTIVE

Chosen over a Flutter mobile app.

**Rationale**
- Zero install for the viva panel — they open a URL on their own laptop. An
  APK sideload during a viva is risk with no upside.
- The real agricultural workflow is *snapshot diagnosis* (photograph a leaf,
  get a result), not real-time video. Web meets that fully.
- Puts YOLOv12-s and YOLOv12-l side by side on one screen, which is the actual
  thesis contribution. Awkward on a phone.
- The official Flutter route (`ultralytics_yolo` plugin) consumes TFLite, which
  is unavailable to us — see D-002. The remaining Flutter route
  (`flutter_onnxruntime`) requires hand-written letterboxing and NMS in Dart.

**Trade-off accepted:** no native camera-stream performance. Mitigated by
D-004 — WebGPU reaches 26.6 FPS in-browser, which is near-real-time anyway.

**Revisit if:** the supervisor explicitly requires a native mobile artifact.

---

### D-002 — TFLite export: **rejected** (blocked upstream)
**Date:** 2026-08-23 · **Status:** ACTIVE

**Rationale.** YOLOv12's attention layers break `onnx2tf` conversion. This is a
documented, unresolved Ultralytics issue affecting YOLO10/11/12
(ultralytics/ultralytics#23131). Not a configuration problem on our side.

**Consequence.** Closes the official `ultralytics_yolo` Flutter plugin, which
consumes `.tflite` on Android. Major input to D-001.

**Note.** Direct local confirmation was not completed — the TensorFlow install
failed on a full disk. The upstream breakage is sufficient grounds regardless.

---

### D-003 — Inference location: **client-side**, not a hosted API
**Date:** 2026-08-23 · **Status:** ACTIVE

The model runs in the visitor's browser. No inference server.

**Rationale.** This is the decision that protects the thesis argument. The
thesis claims YOLOv12-s is the *optimal edge model*. If inference runs on a
server, the demo shows a cloud service and an examiner may fairly ask why model
size mattered at all. Client-side inference makes the demo *evidence for* the
claim rather than a contradiction of it.

**Secondary benefits:** free, no cold start, no per-inference cost, works
offline after first load, no API keys to leak or rotate.

**Alternatives considered and rejected as the primary demo**
| Option | Why rejected |
|---|---|
| Hugging Face Spaces (Gradio) | Server-side inference — undercuts edge claim. Free tier sleeps after 48 h with 30–90 s cold start. *Still viable as an optional secondary exhibit.* |
| Roboflow hosted API | Server-side. Also: docs require weights trained with the `sunsmarterjie/yolov12` fork; ours are official `ultralytics` 8.4.96 — compatibility unverified. Free plan forces a **public** workspace. |
| Kaggle | Not a serving platform at all. No persistent HTTP endpoint. (Kaggle *Models* can host weights for download — useful for reproducibility, not for inference.) |

---

### D-004 — Runtime: ONNX via **ONNX Runtime Web**, WebGPU primary / WASM fallback
**Date:** 2026-08-23 · **Status:** ACTIVE · **Verified end-to-end**

**Evidence** — actual model, real browser, full pipeline (letterbox → inference
→ NMS), measured on Apple M2 Pro:

| Backend | Model | Inference | FPS | Detections | Correct |
|---|---|---|---|---|---|
| Python CPU *(ground truth)* | fp32 `.pt` | 176 ms | 5.7 | 21 x miner | baseline |
| WASM | fp32 36 MB | 599 ms | 1.7 | 21 x miner | yes |
| WASM | int8 9.8 MB | 648 ms | 1.5 | 20 x miner | approx |
| **WebGPU** | **fp32 36 MB** | **38 ms** | **26.6** | 21 x miner | **yes** |
| WebGPU | int8 9.8 MB | 692 ms | 1.4 | 79 x garbage | **NO** |

Ground-truth confidences `[0.63, 0.58, 0.55, 0.52, 0.51]`; browser returned
`[0.62, 0.58, 0.55, 0.53, 0.51]`. Numerically faithful — this also validates
the JS preprocessing and NMS against Ultralytics behaviour.

**Findings**
1. **YOLOv12 attention ops run correctly under ONNX Runtime Web.** This was the
   single largest risk in the plan. It is closed.
2. **26.6 FPS in a browser** against the thesis's 44.4 FPS on a T4 — strong
   support for edge deployability, demonstrable live rather than argued.
3. WASM fallback at 1.7 FPS is too slow for live video but fine for snapshot
   diagnosis, which is the real use case.

**Caveat.** 26.6 FPS is on an M2 Pro. Mid-range Android will be lower —
plausibly 5–15 FPS on WebGPU, **not yet measured**. See OQ-4.

---

### D-005 — Model precision: **fp32**. int8 quantization rejected
**Date:** 2026-08-23 · **Status:** ACTIVE
**Supersedes:** an earlier verbal recommendation to ship int8 for size

**Reversal.** int8 was initially recommended on size grounds (9.8 MB vs 37.3 MB).
The browser probe showed that to be wrong.

**Rationale**
1. **int8 breaks WebGPU — a correctness failure, not degradation.** It returned
   79 detections of `cercospora`/`rust` at confidence exactly `1.00`, where
   truth is 21 x `miner`. Quantized ops fall off the WebGPU path and corrupt.
2. **int8 gains nothing on WASM** — 648 ms vs 599 ms, i.e. *slower* than fp32.

int8's only benefit was a 26 MB smaller download, paid for with the best
backend and with correctness. Not a trade worth making.

**Consequence.** Ship the 37.3 MB fp32 model. This drives the hosting
constraint in D-006.

---

### D-006 — Hosting: **pending** (constraints established)
**Date:** 2026-08-23 · **Status:** SUPERSEDED by D-009 / D-010

The 37.3 MB fp32 model from D-005 constrains the choice:

| Host | Per-file limit | Custom headers (COOP/COEP) | Verdict |
|---|---|---|---|
| **GitHub Pages** | 100 MB (1 GB site) | No — needs `coi-serviceworker` shim | Model **fits**. Simplest. |
| **Cloudflare Pages** | **25 MiB** | Yes, via `_headers` | Model **exceeds limit** — would need R2 public bucket |
| Netlify | generous | Yes, via `_headers` | Viable |

**Note.** COOP/COEP only affect *multi-threaded WASM* (the fallback path).
The WebGPU primary path does not require cross-origin isolation.

**Correction to earlier advice.** Cloudflare Pages was suggested before this
limit was checked. At 37.3 MB the model exceeds its 25 MiB per-file cap, so
Cloudflare Pages is not a drop-in choice without R2.

### D-007 — Interaction: **image upload only** (no live camera)
**Date:** 2026-08-23 · **Status:** ACTIVE · **Closes:** OQ-1

User chose upload-only. Pick or drag a photo, see boxes drawn on it.

**Rationale.** Matches the real agricultural workflow (snapshot diagnosis).
Works identically on every device, needs no camera permission, and cannot fail
in a viva room. Examiners can also try their own test images.

**Trade-off accepted:** the 26.6 FPS WebGPU result is not shown as live video.
Mitigate by displaying measured per-image inference time in the UI, so the
speed difference between s and l is still visible as a number.

---

### D-008 — Comparison view: **YOLOv12-s vs -l side by side**
**Date:** 2026-08-23 · **Status:** ACTIVE · **Closes:** OQ-2

Both models run on the same uploaded image; results and timings shown together.

**Rationale.** This *is* the thesis contribution, made tangible — the examiner
sees s win on both speed and accuracy on an image of their choosing, rather
than reading it in a table.

**Cost:** +105.9 MB download for the l model. Drives D-010.

---

### D-009 — Hosting: **GitHub Pages**
**Date:** 2026-08-23 · **Status:** ACTIVE · **Closes:** OQ-3

**Rationale.** Free, already-owned account, simplest deployment.

**Known limitation.** Cannot set COOP/COEP headers natively, so multi-threaded
WASM is unavailable without a `coi-serviceworker` shim. This affects only the
slow fallback path — **WebGPU, the primary path, is unaffected.**

---

### D-010 — Model files hosted on **Hugging Face Hub**, not in the repo
**Date:** 2026-08-23 · **Status:** ACTIVE · **Verified**

**Conflict that forced this.** D-008 (show YOLOv12-l) and D-009 (GitHub Pages)
are incompatible as stated: the l model is **105.9 MB** and GitHub rejects any
file over **100 MB** — it cannot even be committed, let alone served.

**Resolution.** GitHub Pages hosts the app bundle only. Both `.onnx` files live
in a public Hugging Face Hub model repo and are fetched cross-origin at runtime.

**Verified 2026-08-24 against the LIVE repo** `niroj-ebpearls/coffee-leaf-yolov12`
(earlier checked against a proxy repo on 2026-08-23; now confirmed on the real one):

| Step | Result |
|---|---|
| `resolve/main/...` 302 redirect | `access-control-allow-origin: https://nirojmagar.github.io` |
| CDN 200 response | `access-control-allow-origin: *` |
| `accept-ranges` | `bytes` on both files — progressive loading works |
| `yolov12s.onnx` | **37,272,582 bytes** — valid ONNX, producer `pytorch`, input `images` |
| `yolov12l.onnx` | **105,853,902 bytes** |
| Truncation check | head and tail both readable — upload intact |

So a page served from `*.github.io` can fetch both models without a proxy.

**Benefits beyond fixing the conflict**
- Repo stays small — no ~143 MB of binaries in git history
- HF Hub is a natural, citable home for thesis model artifacts
- Range support enables real download-progress UI, which matters at 143 MB

**Alternatives rejected:** Git LFS (GitHub Pages does not serve LFS content
correctly); splitting the l model into <100 MB chunks (needless complexity);
switching host to Netlify (also viable, but discards D-009 unnecessarily).

---

## Open questions

| ID | Question | Blocks |
|---|---|---|
| ~~OQ-1~~ | ~~Upload only, or live camera?~~ | **CLOSED** -> D-007 (upload only) |
| ~~OQ-2~~ | ~~Show s vs l side by side?~~ | **CLOSED** -> D-008 (yes) |
| ~~OQ-3~~ | ~~Where to host?~~ | **CLOSED** -> D-009 (GitHub Pages) + D-010 (models on HF Hub) |
| OQ-4 | Real FPS on a mid-range Android phone | Strength of field-usability claim. Not blocking. |
| OQ-5 | Does Roboflow accept official-`ultralytics` YOLOv12 weights? | Only if a hosted-API exhibit is wanted |
| OQ-6 | Does D-006's 25 MiB note still matter? | No — superseded by D-010; models are off-host entirely |

---

## Rejected / not pursued

- **TFLite** — broken upstream (D-002)
- **int8 quantization** — breaks WebGPU (D-005)
- **Server-side inference as the primary demo** — undercuts the thesis claim (D-003)
- **Kaggle as a serving platform** — not one

---

## Probe artifacts (throwaway — deleted)

A disposable Python venv and browser harness were built on 2026-08-23 to
produce the D-004 evidence, then wiped by macOS temp cleanup. Nothing of value
was lost; all findings are recorded above. Regeneration steps are in
`ENVIRONMENT_SETUP.md`.
