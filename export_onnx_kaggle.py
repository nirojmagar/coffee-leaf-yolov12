# =============================================================================
#  Export trained YOLOv12 weights -> ONNX, verify properly, push to Hugging Face
#  Run on Kaggle. CPU only — do NOT attach a GPU, it changes nothing.
#
#  SETUP
#    1. Add Input -> attach your NB02 output (has checkpoints/yolov12*_best.pt)
#       and your NB01 data-prep output (supplies test images for verification)
#    2. For the upload step, Add-ons -> Secrets -> add a secret labelled
#       exactly  HF_TOKEN  — a WRITE token from
#       https://huggingface.co/settings/tokens
#       Make sure it is TOGGLED ON for this notebook.
#
#  Safe to re-run: export is skipped if the .onnx already exists.
#  If HF_TOKEN is missing the notebook does NOT crash — it zips the models to
#  /kaggle/working so you can download them from the notebook Output tab.
#
#  Reference: Code/demo-app/docs/ENVIRONMENT_SETUP.md section A
# =============================================================================

# ----------------------------------------------------------------------------
# CELL 1 — dependencies
# ----------------------------------------------------------------------------
!pip install -q ultralytics onnx onnxslim onnxruntime huggingface_hub

import sys, ultralytics, onnx, onnxruntime
print("python     ", sys.version.split()[0])
print("ultralytics", ultralytics.__version__)
print("onnx       ", onnx.__version__)
print("onnxruntime", onnxruntime.__version__)


# ----------------------------------------------------------------------------
# CELL 2 — locate the trained weights
# ----------------------------------------------------------------------------
from pathlib import Path

WANTED = ["yolov12s_best.pt", "yolov12l_best.pt"]
found = {}

for name in WANTED:
    hits = sorted(Path("/kaggle/input").rglob(name))
    if hits:
        found[name] = hits[0]
        print(f"OK    {name:22s} {hits[0]}  ({hits[0].stat().st_size/1e6:.1f} MB)")
    else:
        print(f"MISS  {name:22s} not found under /kaggle/input")

if not found:
    print("\nNothing found. Attached inputs:")
    for p in sorted(Path("/kaggle/input").glob("*")):
        print("   ", p)
    raise SystemExit("Attach the dataset with your NB02 checkpoints, then re-run.")


# ----------------------------------------------------------------------------
# CELL 3 — export to ONNX
# ----------------------------------------------------------------------------
# imgsz=640      matches training
# opset=13       verified against ONNX Runtime Web 1.27.0
# simplify=True  graph cleanup via onnxslim
#
# DO NOT quantize to int8 — corrupts output under WebGPU, slower on WASM (D-005)
# DO NOT use format='tflite' — broken upstream for YOLOv12 (D-002)
#
# Ultralytics writes the .onnx NEXT TO the source .pt, and /kaggle/input is
# READ-ONLY, so each .pt is copied into /kaggle/working first. Exporting
# straight from /kaggle/input fails with:
#   OSError: [Errno 30] Read-only file system

from ultralytics import YOLO
import shutil

OUT     = Path("/kaggle/working/onnx");    OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS = Path("/kaggle/working/weights"); WEIGHTS.mkdir(parents=True, exist_ok=True)

exported, local_pt = {}, {}

for name, pt in found.items():
    tag = "yolov12s" if "12s" in name else "yolov12l"

    work_pt = WEIGHTS / name
    if not work_pt.exists():
        shutil.copy2(pt, work_pt)
    local_pt[tag] = work_pt

    dst = OUT / f"{tag}.onnx"
    if dst.exists():
        exported[tag] = dst
        print(f"SKIP  {tag}: already exported ({dst.stat().st_size/1e6:.1f} MB)")
        continue

    print(f"\n=== exporting {tag} ===")
    m = YOLO(str(work_pt))
    print("classes:", m.names)
    assert len(m.names) == 5, f"expected 5 classes, got {len(m.names)}"
    assert list(m.names.values()) == ["rust", "miner", "phoma", "cercospora", "healthy"], \
        f"UNEXPECTED CLASS ORDER: {m.names} — the web app depends on this order"

    src = Path(m.export(format="onnx", imgsz=640, simplify=True, opset=13))
    if src.resolve() != dst.resolve():
        shutil.move(str(src), dst)
    exported[tag] = dst
    print(f"-> {dst}  ({dst.stat().st_size/1e6:.1f} MB)")

print("\nExported:", {k: f"{v.stat().st_size/1e6:.1f} MB" for k, v in exported.items()})


# ----------------------------------------------------------------------------
# CELL 4 — verify ONNX against PyTorch  (the real test)
# ----------------------------------------------------------------------------
# Samples many images and judges the DISTRIBUTION of disagreement. A single
# image cannot distinguish a broken export from ordinary fp32 kernel
# differences between PyTorch and ONNX Runtime.
#
# Class disagreement is the red flag. Small confidence drift is expected.

import statistics as stats

N_IMAGES = 25
CONF, IOU = 0.25, 0.45
MAX_COUNT_MISMATCH_RATE = 0.05   # <=5% of images may differ in detection count
MAX_MEAN_DRIFT          = 0.02
MAX_ABS_DRIFT           = 0.10

root = Path("/kaggle/input")
imgs = sorted(root.glob("**/images/test/*.jpg"))[:N_IMAGES]
if not imgs:
    imgs = sorted(root.glob("**/test/**/*.jpg"))[:N_IMAGES]
if not imgs:
    imgs = sorted(root.glob("**/*.jpg"))[:N_IMAGES]

verify_passed = {}

if not imgs:
    print("No images found — skipping verification.")
else:
    print(f"verifying on {len(imgs)} images\n")
    for tag, onnx_p in exported.items():
        pt_p = local_pt[tag]
        m_pt, m_ox = YOLO(str(pt_p)), YOLO(str(onnx_p))

        n_pt_tot = n_ox_tot = cls_mismatch = 0
        mismatched, drifts = [], []

        for img in imgs:
            r_pt = m_pt.predict(str(img), conf=CONF, iou=IOU, verbose=False)[0]
            r_ox = m_ox.predict(str(img), conf=CONF, iou=IOU, verbose=False)[0]

            c_pt = sorted([float(c) for c in r_pt.boxes.conf], reverse=True)
            c_ox = sorted([float(c) for c in r_ox.boxes.conf], reverse=True)
            n_pt_tot += len(c_pt); n_ox_tot += len(c_ox)

            if len(c_pt) != len(c_ox):
                mismatched.append((img.name, len(c_pt), len(c_ox)))
            drifts += [abs(a - b) for a, b in zip(c_pt, c_ox)]

            if sorted(int(c) for c in r_pt.boxes.cls) != sorted(int(c) for c in r_ox.boxes.cls):
                cls_mismatch += 1

        rate   = len(mismatched) / len(imgs)
        mean_d = stats.mean(drifts) if drifts else 0.0
        max_d  = max(drifts) if drifts else 0.0
        p95_d  = sorted(drifts)[int(len(drifts)*0.95)] if len(drifts) > 20 else max_d

        print(f"=== {tag} ===")
        print(f"  detections      pt={n_pt_tot}  onnx={n_ox_tot}")
        print(f"  count mismatch  {len(mismatched)}/{len(imgs)} images ({rate:.0%})")
        print(f"  class mismatch  {cls_mismatch}/{len(imgs)} images")
        print(f"  conf drift      mean={mean_d:.4f}  p95={p95_d:.4f}  max={max_d:.4f}")
        if mismatched[:3]:
            print(f"  examples        {mismatched[:3]}")

        ok = (rate <= MAX_COUNT_MISMATCH_RATE and mean_d <= MAX_MEAN_DRIFT
              and max_d <= MAX_ABS_DRIFT and cls_mismatch == 0)
        verify_passed[tag] = ok
        print(f"  VERDICT         {'PASS' if ok else 'FAIL'}")
        if not ok:
            if cls_mismatch:
                print(f"    !! {cls_mismatch} images disagree on CLASS — this is serious")
            if rate > MAX_COUNT_MISMATCH_RATE:
                print(f"    - count mismatch {rate:.0%} > {MAX_COUNT_MISMATCH_RATE:.0%}")
            if mean_d > MAX_MEAN_DRIFT:
                print(f"    - mean drift {mean_d:.4f} > {MAX_MEAN_DRIFT}")
            if max_d > MAX_ABS_DRIFT:
                print(f"    - max drift {max_d:.4f} > {MAX_ABS_DRIFT}")
        print()

    if all(verify_passed.values()):
        print("All models verified. Safe to upload.")
    else:
        print("At least one model FAILED verification — inspect before uploading.")


# ----------------------------------------------------------------------------
# CELL 5 — push to Hugging Face
# ----------------------------------------------------------------------------
# Does NOT crash if the token is missing. Falls back to zipping the models into
# /kaggle/working so you can download them from the notebook Output tab.

REPO_ID = "niroj-ebpearls/coffee-leaf-yolov12"

import os
from huggingface_hub import HfApi

def get_hf_token():
    """Try Kaggle Secrets, then env var. Returns None if unavailable."""
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print(f"Kaggle secret 'HF_TOKEN' unavailable: {type(e).__name__}")
    return os.environ.get("HF_TOKEN") or None

token = get_hf_token()
uploaded = False

if not token:
    print("""
--------------------------------------------------------------------------
  NO HF TOKEN — skipping upload (this is not a crash)

  To enable direct upload:
    1. https://huggingface.co/settings/tokens -> New token -> type WRITE
    2. Kaggle: Add-ons -> Secrets -> Add secret
         Label:  HF_TOKEN        (exact, case-sensitive)
         Value:  <paste token>
    3. Toggle it ON for this notebook, then re-run this cell only.

  Meanwhile the models are being zipped for manual download below.
--------------------------------------------------------------------------
""")
else:
    try:
        api = HfApi(token=token)
        who = api.whoami()
        print("authenticated as:", who.get("name"))

        api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
        print("repo ready:", f"https://huggingface.co/{REPO_ID}")

        for tag, path in exported.items():
            print(f"uploading {tag}.onnx ({path.stat().st_size/1e6:.1f} MB) ...")
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=f"{tag}.onnx",
                repo_id=REPO_ID,
                repo_type="model",
            )
            print(f"  done")
        uploaded = True

        print("\nFetch URLs for the web app:")
        for tag in exported:
            print(f"  https://huggingface.co/{REPO_ID}/resolve/main/{tag}.onnx")
    except Exception as e:
        print(f"\nUPLOAD FAILED: {type(e).__name__}: {e}")
        print("Models are still zipped below for manual upload.")

# fallback: always leave a downloadable copy in the notebook output
if not uploaded:
    zip_path = shutil.make_archive("/kaggle/working/coffee_leaf_onnx", "zip", str(OUT))
    print(f"\nZipped for manual download: {zip_path} "
          f"({Path(zip_path).stat().st_size/1e6:.1f} MB)")
    print("Commit the notebook, open the Output tab, download it, then drag the")
    print(f"two .onnx files into https://huggingface.co/new (owner niroj-ebpearls,")
    print("name coffee-leaf-yolov12, type Model, Public).")


# ----------------------------------------------------------------------------
# CELL 6 — model card  (only runs if the upload succeeded)
# ----------------------------------------------------------------------------
CARD = """---
license: mit
library_name: ultralytics
tags:
  - object-detection
  - yolov12
  - onnx
  - agriculture
  - plant-disease
---

# Coffee Leaf Disease Detection — YOLOv12

ONNX exports from the MCA-IV thesis *Comparative Analysis of YOLOv12 Model for
Coffee Leaf Disease Detection (S vs L)* by Niroj Magar.

Intended for **in-browser inference** via ONNX Runtime Web — the models run on
the viewer's device, with no inference server.

## Classes

Index order is significant and must be preserved by any consumer:

| Index | Class |
|---|---|
| 0 | rust |
| 1 | miner |
| 2 | phoma |
| 3 | cercospora |
| 4 | healthy |

## Files

| File | Size | Parameters |
|---|---|---|
| `yolov12s.onnx` | 37.3 MB | 9.23 M |
| `yolov12l.onnx` | 105.9 MB | 26.34 M |

## Specification

- Input `1x3x640x640`, output `(1, 9, 8400)` = 4 box coords + 5 class scores
- **Static batch size 1**
- Exported with `opset=13`, `simplify=True`, fp32
- **Not int8 quantized** — quantization corrupts output under WebGPU

Post-processing is not included in the graph: consumers must apply the
confidence filter, per-class NMS, and letterbox inversion themselves.

## Results (from the thesis)

| Model | mAP50 | mAP50-95 | F1 | FPS (T4) |
|---|---|---|---|---|
| YOLOv12-s | 0.702 | 0.482 | 0.688 | 44.4 |
| YOLOv12-l | 0.682 | 0.465 | 0.660 | 28.9 |

YOLOv12-s outperforms YOLOv12-l on this dataset while being roughly 3x faster —
the larger model overfits limited, class-imbalanced data.

## Datasets

BRACOL, RoCoLe, and a context-specific field-collected dataset (Letang);
5,992 images combined. Rust-heavy class imbalance is a documented limitation.

## Limitations

- Trained on a rust-heavy, imbalanced dataset; per-class mAP50-95 for diseases
  ranges 0.29-0.40, while `healthy` reaches 0.96 and inflates the overall figure
- Not validated for coffee varieties or growing conditions outside the source datasets
"""

if uploaded:
    Path("/kaggle/working/README.md").write_text(CARD)
    api.upload_file(
        path_or_fileobj="/kaggle/working/README.md",
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="model",
    )
    print("model card uploaded ->", f"https://huggingface.co/{REPO_ID}")
else:
    Path("/kaggle/working/README.md").write_text(CARD)
    print("model card written to /kaggle/working/README.md — upload it alongside")
    print("the .onnx files if you are doing this manually.")
