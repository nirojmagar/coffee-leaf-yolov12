# Coffee Leaf Disease Detection — Demo App

Demonstration application for the thesis *Comparative Analysis of YOLOv12 Model
for Coffee Leaf Disease Detection (S vs L)* — MCA-IV, Niroj Magar.

**Status (2026-08-24): spec written, usernames confirmed, awaiting your sign-off.
No application code written yet.**

| | |
|---|---|
| App will deploy to | `https://nirojmagar.github.io/coffee-leaf-yolov12/` |
| Models **live now** | https://huggingface.co/niroj-ebpearls/coffee-leaf-yolov12 |

---

## What this is

A browser-based demo that runs the trained YOLOv12-s detector **entirely on the
viewer's device** — no inference server. Someone opens a URL, supplies a coffee
leaf image, and sees detected diseases with bounding boxes and confidences.

Running client-side is deliberate. The thesis argues YOLOv12-s is the *optimal
edge model*; a server-side demo would quietly contradict that. See
`DECISION_LOG.md` D-003.

---

## Documents

| Document | Contents |
|---|---|
| [`DECISION_LOG.md`](DECISION_LOG.md) | Every decision, rationale, and the measured evidence. Includes one documented reversal (int8). |
| [`ENVIRONMENT_SETUP.md`](ENVIRONMENT_SETUP.md) | Every requirement to set up and build. Exact versions, commands, gotchas, verification checklist. |
| [`DESIGN_SPEC.md`](DESIGN_SPEC.md) | The design: architecture, components, data flow, timing methodology, testing, acceptance criteria. |

---

## Established so far

**Verified by running the real model in a real browser:**

| Backend | Inference | FPS | Correct |
|---|---|---|---|
| WebGPU (primary) | 38 ms | **26.6** | yes |
| WASM (fallback) | 599 ms | 1.7 | yes |

- YOLOv12's attention layers **do** run under ONNX Runtime Web — the largest
  technical risk, now closed
- Browser output is numerically faithful to Python ground truth
- 26.6 FPS in-browser against the thesis's 44.4 FPS on a T4 — the edge claim can
  be *demonstrated live*, not merely argued

**Ruled out:** TFLite (broken upstream for YOLOv12), int8 quantization
(corrupts WebGPU output), server-side inference as the primary demo
(undercuts the thesis claim), Flutter (see D-001).

---

## Open questions

All three blocking questions are now answered:

| ID | Question | Answer |
|---|---|---|
| OQ-1 | Upload only, or live camera? | **Upload only** (D-007) |
| OQ-2 | Compare s vs l? | **Yes, side by side** (D-008) |
| OQ-3 | Hosting? | **GitHub Pages** app + **HF Hub** models (D-009/D-010) |
| OQ-4 | FPS on a mid-range Android phone | Open — measure after deploy |
| OQ-5 | Roboflow weight compatibility | Open — only if a hosted-API exhibit is added |

---

## Quick orientation for a new session

1. Read `DECISION_LOG.md` — decisions D-001..D-010 and why
2. Read `DESIGN_SPEC.md` — what is being built
3. Read `ENVIRONMENT_SETUP.md` section A — regenerate the ONNX exports
   (probe artifacts were temporary and have been deleted)
