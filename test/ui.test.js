import { describe, it, expect } from 'vitest';
import { formatMetrics, backendLabel } from '../src/ui.js';

describe('formatMetrics', () => {
  it('formats a WebGPU result', () => {
    const m = formatMetrics({
      medianMs: 37.7, fps: 26.6, detections: new Array(21),
      spec: { params: '9.23 M', bytes: 37272582 },
    });
    expect(m.time).toBe('37.7 ms');
    expect(m.fps).toBe('26.6');
    expect(m.count).toBe('21');
    expect(m.params).toBe('9.23 M');
    expect(m.size).toBe('37.3 MB');
  });

  it('formats sub-millisecond and large values sensibly', () => {
    const m = formatMetrics({
      medianMs: 340.9, fps: 2.9, detections: [],
      spec: { params: '26.34 M', bytes: 105853902 },
    });
    expect(m.time).toBe('340.9 ms');
    expect(m.count).toBe('0');
    expect(m.size).toBe('105.9 MB');
  });
});

describe('backendLabel', () => {
  it('names WebGPU plainly', () => {
    expect(backendLabel('webgpu')).toBe('WebGPU (fast)');
  });

  it('says WASM is slower, so the two timings are not read as comparable', () => {
    expect(backendLabel('wasm')).toMatch(/WebAssembly/);
    expect(backendLabel('wasm')).toMatch(/slower/);
  });
});
