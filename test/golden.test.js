// test/golden.test.js
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { letterboxParams } from '../src/geometry.js';
import { decodeOutput } from '../src/decode.js';
import { NUM_ANCHORS } from '../src/constants.js';

const here = dirname(fileURLToPath(import.meta.url));
const truth = JSON.parse(readFileSync(join(here, 'fixtures/letang_101.expected.json'), 'utf8'));

describe('golden fixture metadata', () => {
  it('describes a 512x512 image', () => {
    expect(truth.width).toBe(512);
    expect(truth.height).toBe(512);
  });

  it('letterboxes with no padding (square source)', () => {
    const p = letterboxParams(truth.width, truth.height, 640);
    expect(p.padX).toBe(0);
    expect(p.padY).toBe(0);
    expect(p.scale).toBeCloseTo(1.25, 5);
  });
});

describe('decode reproduces the ground-truth shape', () => {
  it('recovers 21 miner detections from a synthesised tensor', () => {
    // Synthesise 21 well-separated 'miner' boxes at the recorded confidences,
    // padding the remainder with the lowest value.
    const data = new Float32Array(9 * NUM_ANCHORS);
    const confs = [...truth.topConfidences];
    while (confs.length < truth.expectedCount) confs.push(0.3);

    confs.forEach((score, k) => {
      const i = k * 100;                       // spread anchors so NMS keeps all
      data[0 * NUM_ANCHORS + i] = 40 + k * 25; // cx, well separated
      data[1 * NUM_ANCHORS + i] = 40 + k * 25; // cy
      data[2 * NUM_ANCHORS + i] = 16;          // w
      data[3 * NUM_ANCHORS + i] = 16;          // h
      data[(4 + 1) * NUM_ANCHORS + i] = score; // class 1 = miner
    });

    const params = letterboxParams(truth.width, truth.height, 640);
    const dets = decodeOutput(data, [1, 9, NUM_ANCHORS], params);

    expect(dets).toHaveLength(truth.expectedCount);
    expect([...new Set(dets.map(d => d.className))]).toEqual(truth.expectedClasses);

    const top = dets.slice(0, truth.topConfidences.length).map(d => d.score);
    top.forEach((s, i) => {
      expect(Math.abs(s - truth.topConfidences[i])).toBeLessThanOrEqual(truth.tolerance);
    });
  });

  it('keeps all boxes inside the original image bounds', () => {
    const data = new Float32Array(9 * NUM_ANCHORS);
    data[0 * NUM_ANCHORS + 0] = 320;
    data[1 * NUM_ANCHORS + 0] = 320;
    data[2 * NUM_ANCHORS + 0] = 2000;          // absurdly wide box
    data[3 * NUM_ANCHORS + 0] = 2000;
    data[(4 + 1) * NUM_ANCHORS + 0] = 0.9;

    const params = letterboxParams(truth.width, truth.height, 640);
    const [d] = decodeOutput(data, [1, 9, NUM_ANCHORS], params);
    expect(d.x1).toBeGreaterThanOrEqual(0);
    expect(d.y1).toBeGreaterThanOrEqual(0);
    expect(d.x2).toBeLessThanOrEqual(truth.width);
    expect(d.y2).toBeLessThanOrEqual(truth.height);
  });
});
