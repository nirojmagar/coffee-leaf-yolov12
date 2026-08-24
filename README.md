# Coffee Leaf Disease Detection — Demo

Live: https://nirojmagar.github.io/coffee-leaf-yolov12/

Browser-based demo for the MCA-IV thesis *Comparative Analysis of YOLOv12 Model
for Coffee Leaf Disease Detection (S vs L)* by Niroj Magar.

Upload a coffee leaf photo and both YOLOv12-s and YOLOv12-l detect diseases
side by side, with timings. **Inference runs entirely in your browser** — no
image is uploaded anywhere.

## Classes

`rust · miner · phoma · cercospora · healthy`

## Models

Fetched at runtime from
[niroj-ebpearls/coffee-leaf-yolov12](https://huggingface.co/niroj-ebpearls/coffee-leaf-yolov12).
They are **not** in this repository — `yolov12l.onnx` is 105.9 MB, over
GitHub's 100 MB file limit.

## Running locally

Use the built preview, not the dev server:

```bash
npm install
npm run dev:preview
```

`npm run dev` serves the UI fine, but Vite's dev server does not serve the
ONNX Runtime `.mjs` glue file that the runtime loads via dynamic `import()`,
so model loading hangs. The production build has no such problem — which is
what gets deployed. Use `npm run dev:preview` for anything involving inference.

Run the test suite with `npm test`.

Design documents: `docs/` in the thesis repository.
