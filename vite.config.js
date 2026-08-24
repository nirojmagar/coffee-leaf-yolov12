import { defineConfig } from 'vite';

export default defineConfig({
  base: '/coffee-leaf-yolov12/',
  build: { outDir: 'dist', assetsInlineLimit: 0 },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  test: { environment: 'node', include: ['test/**/*.test.js'] },
});
