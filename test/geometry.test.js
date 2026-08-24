import { describe, it, expect } from 'vitest';
import { letterboxParams, toOriginalCoords } from '../src/geometry.js';

describe('letterboxParams', () => {
  it('scales a square image with no padding', () => {
    const p = letterboxParams(512, 512, 640);
    expect(p.scale).toBeCloseTo(1.25, 5);
    expect(p.newW).toBe(640);
    expect(p.newH).toBe(640);
    expect(p.padX).toBe(0);
    expect(p.padY).toBe(0);
  });

  it('pads vertically for a landscape image', () => {
    const p = letterboxParams(1280, 640, 640);
    expect(p.scale).toBeCloseTo(0.5, 5);
    expect(p.newW).toBe(640);
    expect(p.newH).toBe(320);
    expect(p.padX).toBe(0);
    expect(p.padY).toBe(160);          // (640-320)/2
  });

  it('pads horizontally for a portrait image', () => {
    const p = letterboxParams(640, 1280, 640);
    expect(p.newW).toBe(320);
    expect(p.newH).toBe(640);
    expect(p.padX).toBe(160);
    expect(p.padY).toBe(0);
  });

  it('never upscales beyond the shorter side ratio', () => {
    const p = letterboxParams(100, 2000, 640);
    expect(p.scale).toBeCloseTo(0.32, 5);   // 640/2000
    expect(p.newH).toBe(640);
    expect(p.newW).toBe(32);
  });
});

describe('toOriginalCoords', () => {
  it('is the exact inverse of letterboxing for a padded image', () => {
    const p = letterboxParams(1280, 640, 640);
    // a box covering the whole visible image area in 640-space
    const box = { x1: 0, y1: 160, x2: 640, y2: 480 };
    const o = toOriginalCoords(box, p);
    expect(o.x1).toBeCloseTo(0, 4);
    expect(o.y1).toBeCloseTo(0, 4);
    expect(o.x2).toBeCloseTo(1280, 4);
    expect(o.y2).toBeCloseTo(640, 4);
  });

  it('round-trips a centre point', () => {
    const p = letterboxParams(800, 600, 640);
    const cx = 400 * p.scale + p.padX;
    const cy = 300 * p.scale + p.padY;
    const o = toOriginalCoords({ x1: cx, y1: cy, x2: cx, y2: cy }, p);
    expect(o.x1).toBeCloseTo(400, 4);
    expect(o.y1).toBeCloseTo(300, 4);
  });

  it('clamps boxes that extend into the padding', () => {
    const p = letterboxParams(1280, 640, 640);
    const o = toOriginalCoords({ x1: -50, y1: 0, x2: 700, y2: 640 }, p);
    expect(o.x1).toBe(0);
    expect(o.y1).toBe(0);
    expect(o.x2).toBe(1280);
    expect(o.y2).toBe(640);
  });
});
