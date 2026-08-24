import { describe, it, expect, vi } from 'vitest';
import { median, runTimed } from '../src/infer.js';
import { INPUT_SIZE } from '../src/constants.js';

describe('median', () => {
  it('handles odd counts', () => expect(median([3, 1, 2])).toBe(2));
  it('handles even counts', () => expect(median([1, 2, 3, 4])).toBe(2.5));
  it('is insensitive to a single outlier', () => {
    expect(median([10, 10, 10, 10, 9999])).toBe(10);
  });
});

/** Fake ORT session returning a fixed output, counting calls. */
function fakeSession() {
  const calls = { n: 0 };
  return {
    calls,
    inputNames: ['images'],
    outputNames: ['output0'],
    async run() {
      calls.n++;
      return { output0: { data: new Float32Array(9 * 8400), dims: [1, 9, 8400] } };
    },
  };
}

describe('runTimed', () => {
  it('runs warmup passes that are excluded from timings', async () => {
    const s = fakeSession();
    const r = await runTimed(s, new Float32Array(3 * INPUT_SIZE * INPUT_SIZE),
                             { warmup: 1, runs: 5, now: () => 0 });
    expect(s.calls.n).toBe(6);            // 1 warmup + 5 timed
    expect(r.samples).toHaveLength(5);
  });

  it('reports the median of the timed runs', async () => {
    const s = fakeSession();
    const seq = [0, 10, 10, 30, 10, 50, 10, 70, 10, 90, 20];
    let i = 0;
    const now = () => seq[i++];
    const r = await runTimed(s, new Float32Array(3 * INPUT_SIZE * INPUT_SIZE),
                             { warmup: 1, runs: 5, now });
    expect(r.samples).toEqual([10, 20, 40, 60, 80]);
    expect(r.medianMs).toBe(40);
    expect(r.fps).toBeCloseTo(1000 / 40, 5);
  });

  it('returns the output tensor and its dims', async () => {
    const s = fakeSession();
    const r = await runTimed(s, new Float32Array(3 * INPUT_SIZE * INPUT_SIZE),
                             { warmup: 0, runs: 1, now: () => 0 });
    expect(r.dims).toEqual([1, 9, 8400]);
    expect(r.output).toBeInstanceOf(Float32Array);
  });

  it('surfaces a readable error if inference throws', async () => {
    const s = { inputNames: ['images'], outputNames: ['output0'],
                run: async () => { throw new Error('kernel failure'); } };
    await expect(runTimed(s, new Float32Array(3 * INPUT_SIZE * INPUT_SIZE),
                          { warmup: 0, runs: 1 })).rejects.toThrow(/kernel failure/);
  });
});
