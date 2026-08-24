import { describe, it, expect, vi } from 'vitest';
import { fetchWithProgress, assertClassOrder } from '../src/modelLoader.js';

function streamingResponse(chunks, totalBytes) {
  return {
    ok: true,
    status: 200,
    headers: { get: (k) => (k.toLowerCase() === 'content-length' ? String(totalBytes) : null) },
    body: {
      getReader() {
        let i = 0;
        return {
          read: async () =>
            i < chunks.length ? { done: false, value: chunks[i++] } : { done: true, value: undefined },
        };
      },
    },
  };
}

describe('fetchWithProgress', () => {
  it('assembles chunks into one buffer', async () => {
    const chunks = [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5])];
    global.fetch = vi.fn().mockResolvedValue(streamingResponse(chunks, 5));
    const buf = await fetchWithProgress('http://x/model.onnx', 5, () => {});
    expect(new Uint8Array(buf)).toEqual(new Uint8Array([1, 2, 3, 4, 5]));
  });

  it('reports monotonically increasing progress ending at 1', async () => {
    const chunks = [new Uint8Array(50), new Uint8Array(50)];
    global.fetch = vi.fn().mockResolvedValue(streamingResponse(chunks, 100));
    const seen = [];
    await fetchWithProgress('http://x/m.onnx', 100, (f) => seen.push(f));
    expect(seen[seen.length - 1]).toBeCloseTo(1, 5);
    for (let i = 1; i < seen.length; i++) expect(seen[i]).toBeGreaterThanOrEqual(seen[i - 1]);
  });

  it('throws a readable error on HTTP failure', async () => {
    global.fetch = vi.fn().mockResolvedValue({ ok: false, status: 404, statusText: 'Not Found' });
    await expect(fetchWithProgress('http://x/missing.onnx', 10, () => {}))
      .rejects.toThrow(/404/);
  });
});

describe('assertClassOrder', () => {
  const good = JSON.stringify({ 0: 'rust', 1: 'miner', 2: 'phoma', 3: 'cercospora', 4: 'healthy' });

  it('accepts the trained order', () => {
    expect(() => assertClassOrder({ metadata: { names: good } })).not.toThrow();
  });

  it('throws when the order is permuted', () => {
    const bad = JSON.stringify({ 0: 'miner', 1: 'rust', 2: 'phoma', 3: 'cercospora', 4: 'healthy' });
    expect(() => assertClassOrder({ metadata: { names: bad } })).toThrow(/class order/i);
  });

  it('throws when the class count is wrong', () => {
    const bad = JSON.stringify({ 0: 'rust', 1: 'miner' });
    expect(() => assertClassOrder({ metadata: { names: bad } })).toThrow(/class/i);
  });

  it('does not throw when metadata is absent', () => {
    expect(() => assertClassOrder({ metadata: {} })).not.toThrow();
  });
});
