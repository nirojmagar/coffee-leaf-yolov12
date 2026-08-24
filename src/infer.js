import * as ort from 'onnxruntime-web';
import { INPUT_SIZE } from './constants.js';

export function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Run inference with the timing methodology from DESIGN_SPEC §7:
 *   - warm up first (a cold run includes shader compilation and allocation,
 *     which would unfairly penalise the larger model)
 *   - time only session.run, not pre/post-processing
 *   - report the median of N runs, not a single sample
 *
 * Callers MUST invoke this sequentially per model. Running two models
 * concurrently makes them contend for the GPU and distorts both timings.
 */
export async function runTimed(session, tensorData, opts = {}) {
  const {
    warmup = 1,
    runs = 5,
    now = () => performance.now(),
    size = INPUT_SIZE,
  } = opts;

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const makeFeeds = () => ({
    [inputName]: new ort.Tensor('float32', tensorData, [1, 3, size, size]),
  });

  for (let i = 0; i < warmup; i++) await session.run(makeFeeds());

  const samples = [];
  let last = null;
  for (let i = 0; i < runs; i++) {
    const feeds = makeFeeds();      // fresh tensor per run, deliberately NOT timed
    const t0 = now();
    last = await session.run(feeds);
    samples.push(now() - t0);
  }

  const out = last[outputName];
  const medianMs = median(samples);
  return {
    output: out.data,
    dims: out.dims,
    medianMs,
    fps: medianMs > 0 ? 1000 / medianMs : 0,
    samples,
  };
}
