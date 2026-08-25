import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  fetchWithProgress, assertClassOrder, probeBackend, executionProvidersFor,
} from '../src/modelLoader.js';

function streamingResponse(chunks, totalBytes) {
  return {
    ok: true,
    status: 200,
    headers: {
      get: (k) => (k.toLowerCase() === 'content-length' && totalBytes != null
        ? String(totalBytes)
        : null),
    },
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

  it('assembles correctly with NO content-length (accumulation fallback)', async () => {
    const chunks = [new Uint8Array([9, 8]), new Uint8Array([7]), new Uint8Array([6, 5, 4])];
    global.fetch = vi.fn().mockResolvedValue(streamingResponse(chunks, null));
    const buf = await fetchWithProgress('http://x/m.onnx', 6, () => {});
    expect(new Uint8Array(buf)).toEqual(new Uint8Array([9, 8, 7, 6, 5, 4]));
  });

  it('still assembles correctly when content-length UNDER-states the body', async () => {
    // The pre-allocated buffer would overflow; the reader must spill into the
    // accumulation path rather than silently truncating the model.
    const chunks = [new Uint8Array([1, 2, 3]), new Uint8Array([4, 5, 6])];
    global.fetch = vi.fn().mockResolvedValue(streamingResponse(chunks, 4));
    const buf = await fetchWithProgress('http://x/m.onnx', 4, () => {});
    expect(new Uint8Array(buf)).toEqual(new Uint8Array([1, 2, 3, 4, 5, 6]));
  });

  it('trims the buffer when content-length OVER-states the body', async () => {
    const chunks = [new Uint8Array([1, 2, 3])];
    global.fetch = vi.fn().mockResolvedValue(streamingResponse(chunks, 10));
    const buf = await fetchWithProgress('http://x/m.onnx', 10, () => {});
    expect(new Uint8Array(buf)).toEqual(new Uint8Array([1, 2, 3]));
  });

  it('throws a readable error on HTTP failure', async () => {
    global.fetch = vi.fn().mockResolvedValue({ ok: false, status: 404, statusText: 'Not Found' });
    await expect(fetchWithProgress('http://x/missing.onnx', 10, () => {}))
      .rejects.toThrow(/404/);
  });
});

describe('assertClassOrder', () => {
  // Real Ultralytics format: a Python dict repr — bare integer keys,
  // single-quoted values — embedded in the ONNX file's metadata_props.
  // This is NOT valid JSON, unlike the old (wrong) test fixtures that used
  // JSON.stringify and so never exercised the real parsing path.
  const good = "{0: 'rust', 1: 'miner', 2: 'phoma', 3: 'cercospora', 4: 'healthy'}";

  function namesBuffer(str) {
    return new TextEncoder().encode(str).buffer;
  }

  it('accepts the genuine Ultralytics dict format', () => {
    expect(() => assertClassOrder(namesBuffer(good))).not.toThrow();
  });

  it('reports TRUE when the order was actually verified', () => {
    expect(assertClassOrder(namesBuffer(good))).toBe(true);
  });

  it('throws on a permuted genuine-format string', () => {
    const bad = "{0: 'miner', 1: 'rust', 2: 'phoma', 3: 'cercospora', 4: 'healthy'}";
    expect(() => assertClassOrder(namesBuffer(bad))).toThrow(/class order/i);
  });

  it('throws when a genuine-format string has the wrong class count', () => {
    const bad = "{0: 'rust', 1: 'miner'}";
    expect(() => assertClassOrder(namesBuffer(bad))).toThrow(/class/i);
  });

  it('does not throw when the buffer contains no names dict at all', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    expect(() => assertClassOrder(namesBuffer('just some onnx bytes, no metadata here'))).not.toThrow();
    expect(warn).toHaveBeenCalled();
    warn.mockRestore();
  });

  it('reports FALSE — not silence — when it could not verify', () => {
    // Failing open is deliberate; failing open INVISIBLY is the bug. The flag
    // is what lets the page say the labels are unverified.
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    expect(assertClassOrder(namesBuffer('no metadata here'))).toBe(false);
    expect(assertClassOrder(namesBuffer("{0: 'rust'"))).toBe(false);   // unparseable
    warn.mockRestore();
  });
});

describe('probeBackend', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('is wasm when the browser has no WebGPU at all', async () => {
    vi.stubGlobal('navigator', {});
    expect(await probeBackend()).toBe('wasm');
  });

  it('is wasm when navigator.gpu exists but yields NO adapter', async () => {
    // The case that used to kill the app: Chrome --disable-gpu, VMs, remote
    // desktop, projector machines. `navigator.gpu` is defined, requestAdapter
    // resolves null, and a webgpu-only provider list throws "no available
    // backend found" even though WASM would have run fine.
    vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => null } });
    expect(await probeBackend()).toBe('wasm');
  });

  it('is wasm when requestAdapter rejects', async () => {
    vi.stubGlobal('navigator', {
      gpu: { requestAdapter: async () => { throw new Error('gpu process crashed'); } },
    });
    expect(await probeBackend()).toBe('wasm');
  });

  it('is webgpu only when a real adapter comes back', async () => {
    vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({ name: 'fake' }) } });
    expect(await probeBackend()).toBe('webgpu');
  });
});

describe('executionProvidersFor', () => {
  it('asks for webgpu alone so a failure inside ORT throws instead of silently becoming wasm', () => {
    // NOT ['webgpu', 'wasm']: with 'wasm' in the list, ORT can swap providers
    // internally when webgpu fails during InferenceSession.create, the call
    // still resolves, and loadModel's own catch/backend correction never
    // runs — the badge would then report 'webgpu' for a session that is
    // actually running on wasm. Keep this single-provider.
    expect(executionProvidersFor('webgpu')).toEqual(['webgpu']);
  });

  it('asks for wasm alone when webgpu is not usable', () => {
    expect(executionProvidersFor('wasm')).toEqual(['wasm']);
  });
});
