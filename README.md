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
