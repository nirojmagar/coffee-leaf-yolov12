import { mkdirSync, copyFileSync, readdirSync, existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const src = join(here, '..', 'node_modules', 'onnxruntime-web', 'dist');
const dest = join(here, '..', 'public', 'ort');

if (!existsSync(src)) {
  console.warn('onnxruntime-web not installed yet; skipping ORT asset copy.');
  process.exit(0);
}

mkdirSync(dest, { recursive: true });
let n = 0;
for (const f of readdirSync(src)) {
  if (f.endsWith('.wasm') || f.endsWith('.mjs')) {
    copyFileSync(join(src, f), join(dest, f));
    n++;
  }
}
console.log(`copied ${n} ONNX Runtime asset(s) to public/ort/`);
