import { describe, it, expect } from 'vitest';
import { iou, nms, decodeOutput } from '../src/decode.js';
import { letterboxParams } from '../src/geometry.js';
import { NUM_ANCHORS, CLASS_NAMES } from '../src/constants.js';

describe('iou', () => {
  it('is 1 for identical boxes', () => {
    const b = { x1: 0, y1: 0, x2: 10, y2: 10 };
    expect(iou(b, b)).toBeCloseTo(1, 6);
  });

  it('is 0 for disjoint boxes', () => {
    expect(iou({ x1: 0, y1: 0, x2: 10, y2: 10 },
               { x1: 20, y1: 20, x2: 30, y2: 30 })).toBe(0);
  });

  it('computes partial overlap correctly', () => {
    // 10x10 and 10x10 offset by 5,5 -> intersection 25, union 175
    const v = iou({ x1: 0, y1: 0, x2: 10, y2: 10 },
                  { x1: 5, y1: 5, x2: 15, y2: 15 });
    expect(v).toBeCloseTo(25 / 175, 6);
  });
});

describe('nms', () => {
  it('suppresses a lower-scoring overlapping box of the same class', () => {
    const dets = [
      { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9, classId: 0 },
      { x1: 1, y1: 1, x2: 11, y2: 11, score: 0.5, classId: 0 },
    ];
    expect(nms(dets, 0.45)).toHaveLength(1);
    expect(nms(dets, 0.45)[0].score).toBe(0.9);
  });

  it('does NOT suppress across different classes', () => {
    const dets = [
      { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9, classId: 0 },
      { x1: 1, y1: 1, x2: 11, y2: 11, score: 0.5, classId: 1 },
    ];
    expect(nms(dets, 0.45)).toHaveLength(2);
  });

  it('keeps non-overlapping boxes of the same class', () => {
    const dets = [
      { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9, classId: 0 },
      { x1: 50, y1: 50, x2: 60, y2: 60, score: 0.8, classId: 0 },
    ];
    expect(nms(dets, 0.45)).toHaveLength(2);
  });

  it('returns results sorted by descending score', () => {
    const dets = [
      { x1: 0, y1: 0, x2: 5, y2: 5, score: 0.3, classId: 0 },
      { x1: 50, y1: 50, x2: 55, y2: 55, score: 0.9, classId: 0 },
    ];
    expect(nms(dets, 0.45).map(d => d.score)).toEqual([0.9, 0.3]);
  });
});

/** Build a synthetic (1,9,8400) output with one detection at anchor `idx`. */
function makeOutput({ idx = 0, cx, cy, w, h, classId, score }) {
  const data = new Float32Array(9 * NUM_ANCHORS);
  data[0 * NUM_ANCHORS + idx] = cx;
  data[1 * NUM_ANCHORS + idx] = cy;
  data[2 * NUM_ANCHORS + idx] = w;
  data[3 * NUM_ANCHORS + idx] = h;
  data[(4 + classId) * NUM_ANCHORS + idx] = score;
  return data;
}

describe('decodeOutput', () => {
  const params = letterboxParams(640, 640, 640);   // scale 1, no padding

  it('decodes a single high-confidence detection', () => {
    const data = makeOutput({ cx: 320, cy: 320, w: 100, h: 50, classId: 1, score: 0.9 });
    const dets = decodeOutput(data, [1, 9, NUM_ANCHORS], params);
    expect(dets).toHaveLength(1);
    expect(dets[0].classId).toBe(1);
    expect(dets[0].className).toBe('miner');
    expect(dets[0].score).toBeCloseTo(0.9, 5);
    expect(dets[0].x1).toBeCloseTo(270, 4);   // 320 - 100/2
    expect(dets[0].y1).toBeCloseTo(295, 4);   // 320 - 50/2
    expect(dets[0].x2).toBeCloseTo(370, 4);
    expect(dets[0].y2).toBeCloseTo(345, 4);
  });

  it('drops detections below the confidence threshold', () => {
    const data = makeOutput({ cx: 320, cy: 320, w: 10, h: 10, classId: 0, score: 0.1 });
    expect(decodeOutput(data, [1, 9, NUM_ANCHORS], params)).toHaveLength(0);
  });

  it('picks the highest-scoring class per anchor', () => {
    const data = makeOutput({ cx: 100, cy: 100, w: 20, h: 20, classId: 2, score: 0.6 });
    data[(4 + 4) * NUM_ANCHORS + 0] = 0.8;      // 'healthy' scores higher
    const dets = decodeOutput(data, [1, 9, NUM_ANCHORS], params);
    expect(dets[0].className).toBe('healthy');
    expect(dets[0].score).toBeCloseTo(0.8, 5);
  });

  it('maps coordinates back through letterbox padding', () => {
    const p = letterboxParams(1280, 640, 640);   // scale 0.5, padY 160
    const data = makeOutput({ cx: 320, cy: 320, w: 64, h: 32, classId: 0, score: 0.9 });
    const dets = decodeOutput(data, [1, 9, NUM_ANCHORS], p);
    // cx 320 -> (320-0)/0.5 = 640 ; cy 320 -> (320-160)/0.5 = 320
    expect((dets[0].x1 + dets[0].x2) / 2).toBeCloseTo(640, 3);
    expect((dets[0].y1 + dets[0].y2) / 2).toBeCloseTo(320, 3);
  });

  it('runs NMS before clamping, so edge boxes are not falsely suppressed', () => {
    // Two same-class boxes hanging off the LEFT edge of the frame. Their true
    // IoU in 640-space is well under the 0.45 threshold, but clamping to the
    // image first throws away the region where they differ and leaves two
    // identical 10x20 boxes — IoU 1.0 — so the wider one would swallow the
    // narrower. Ultralytics runs NMS in model space and clips afterwards;
    // this asserts the same order, and that both boxes survive.
    const place = (data, i, { cx, cy, w, h, classId, score }) => {
      data[0 * NUM_ANCHORS + i] = cx;
      data[1 * NUM_ANCHORS + i] = cy;
      data[2 * NUM_ANCHORS + i] = w;
      data[3 * NUM_ANCHORS + i] = h;
      data[(4 + classId) * NUM_ANCHORS + i] = score;
    };
    const data = new Float32Array(9 * NUM_ANCHORS);
    // A: x -500..10, B: x -20..10, both y 0..20, both class 1 (miner)
    place(data, 0, { cx: -245, cy: 10, w: 510, h: 20, classId: 1, score: 0.9 });
    place(data, 1, { cx: -5, cy: 10, w: 30, h: 20, classId: 1, score: 0.8 });

    // The premise: below threshold before clamping, above it after.
    const a640 = { x1: -500, y1: 0, x2: 10, y2: 20 };
    const b640 = { x1: -20, y1: 0, x2: 10, y2: 20 };
    const aClamped = { x1: 0, y1: 0, x2: 10, y2: 20 };
    const bClamped = { x1: 0, y1: 0, x2: 10, y2: 20 };
    expect(iou(a640, b640)).toBeLessThan(0.45);
    expect(iou(aClamped, bClamped)).toBeGreaterThan(0.45);

    const dets = decodeOutput(data, [1, 9, NUM_ANCHORS], params);
    expect(dets).toHaveLength(2);                       // 1 if NMS ran on clamped boxes
    expect(dets[0].score).toBeCloseTo(0.9, 5);
    expect(dets[1].score).toBeCloseTo(0.8, 5);
    // Survivors are still mapped and clamped into the image.
    dets.forEach((d) => {
      expect(d.x1).toBeGreaterThanOrEqual(0);
      expect(d.x2).toBeLessThanOrEqual(640);
    });
  });

  it('assigns every class name from the fixed order', () => {
    CLASS_NAMES.forEach((name, classId) => {
      const data = makeOutput({ cx: 320, cy: 320, w: 10, h: 10, classId, score: 0.9 });
      const dets = decodeOutput(data, [1, 9, NUM_ANCHORS], params);
      expect(dets[0].className).toBe(name);
    });
  });
});
