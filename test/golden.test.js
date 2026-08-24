// test/golden.test.js
//
// WHAT THIS TEST COVERS
//   - The committed fixture is the image the ground truth was measured from:
//     its byte size, its JPEG magic, and the dimensions in its own SOF header
//     are all checked against the recorded values. Swap or re-encode the file
//     and this test says so.
//   - The letterbox geometry that fixture implies: 512x512 -> 640 is scale
//     1.25 with zero padding on both axes.
//   - decode + per-class NMS reproduce the SHAPE of the Python ground truth
//     (21 detections, all `miner`, top confidences within tolerance) from a
//     synthesised tensor carrying those confidences.
//
// WHAT IT DOES NOT COVER — read this before trusting a green run
//   The tensor is synthesised, not inferred. No model runs here, the fixture's
//   pixels are never decoded, and imageDataToTensor is never called. ONNX
//   Runtime Web targets browsers and cannot run in this Node suite, and adding
//   a headless-browser runner was ruled out of scope. So a channel swap in
//   imageDataToTensor, a sign error in padX, or NMS running on the wrong
//   coordinate space would all leave this test green. (The NMS ordering case
//   specifically is covered by test/decode.test.js.)
//
// THE REAL END-TO-END GATE IS MANUAL
//   `npm run dev:preview`, upload test/fixtures/letang_101.jpg, and confirm
//   YOLOv12-s reports 21 detections, all `miner`, top confidence ~0.62.
//   That check — not this file — is what verifies preprocessing against the
//   Python reference. DESIGN_SPEC §11 records it as such.
import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { letterboxParams } from '../src/geometry.js';
import { decodeOutput } from '../src/decode.js';
import { NUM_ANCHORS } from '../src/constants.js';

const here = dirname(fileURLToPath(import.meta.url));
const truth = JSON.parse(readFileSync(join(here, 'fixtures/letang_101.expected.json'), 'utf8'));
const image = readFileSync(join(here, 'fixtures/letang_101.jpg'));

/** Read width/height straight out of the JPEG's own SOF segment. */
function jpegSize(buf) {
  let i = 2;
  while (i < buf.length - 8) {
    if (buf[i] !== 0xff) { i++; continue; }
    const marker = buf[i + 1];
    const isSOF = marker >= 0xc0 && marker <= 0xcf
      && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc;
    if (isSOF) return { height: buf.readUInt16BE(i + 5), width: buf.readUInt16BE(i + 7) };
    i += 2 + buf.readUInt16BE(i + 2);
  }
  throw new Error('no SOF marker found — not a JPEG?');
}

describe('golden fixture file', () => {
  it('is the exact image the ground truth was measured from', () => {
    expect(image.length).toBe(20019);
    expect(image[0]).toBe(0xff);            // JPEG SOI
    expect(image[1]).toBe(0xd8);
  });

  it('carries the recorded dimensions in its own header', () => {
    expect(jpegSize(image)).toEqual({ width: truth.width, height: truth.height });
  });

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

  it('states the agreed confidence tolerance and why it is 0.03', () => {
    // PyTorch<->ONNX parity measured at 0.01, browser<->Python at 0.01; 0.03
    // is the margin over both. DESIGN_SPEC §11 quotes the same number — they
    // used to disagree (0.02 there, 0.03 here), which made "within tolerance"
    // mean two different things depending on what you read.
    expect(truth.tolerance).toBe(0.03);
    expect(truth.toleranceRationale).toMatch(/0\.01/);
  });
});

describe('decode reproduces the ground-truth shape', () => {
  it('recovers 21 miner detections from a SYNTHESISED tensor', () => {
    // Synthesise 21 well-separated 'miner' boxes at the recorded confidences,
    // padding the remainder with the lowest value. This exercises decode and
    // per-class NMS only — see the header comment for what it cannot catch.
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
