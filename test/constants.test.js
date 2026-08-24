import { describe, it, expect } from 'vitest';
import { CLASS_NAMES, MODELS, INPUT_SIZE, NUM_ANCHORS } from '../src/constants.js';

describe('constants', () => {
  it('has the exact trained class order', () => {
    expect(CLASS_NAMES).toEqual(['rust', 'miner', 'phoma', 'cercospora', 'healthy']);
  });

  it('output channel count matches 4 box coords + classes', () => {
    expect(4 + CLASS_NAMES.length).toBe(9);
  });

  it('points at the published model files with known sizes', () => {
    expect(MODELS.s.url).toContain('niroj-ebpearls/coffee-leaf-yolov12');
    expect(MODELS.s.bytes).toBe(37272582);
    expect(MODELS.l.bytes).toBe(105853902);
  });

  it('uses the trained input size and anchor count', () => {
    expect(INPUT_SIZE).toBe(640);
    expect(NUM_ANCHORS).toBe(8400);
  });
});
