import { describe, it, expect } from 'vitest';
import { labelText, layoutLabel } from '../src/renderer.js';

describe('labelText', () => {
  it('formats class and rounded percentage', () => {
    expect(labelText({ className: 'miner', score: 0.634 })).toBe('miner 63%');
  });
  it('rounds to the nearest percent', () => {
    expect(labelText({ className: 'rust', score: 0.9 })).toBe('rust 90%');
  });
});

describe('layoutLabel', () => {
  const metrics = { width: 80, height: 14 };

  it('places the label above the box by default', () => {
    const l = layoutLabel({ x1: 100, y1: 60, x2: 200, y2: 160 }, metrics, 640);
    expect(l.y).toBeLessThan(60);
    expect(l.x).toBe(100);
  });

  it('flips the label inside the box when it would clip the top', () => {
    const l = layoutLabel({ x1: 10, y1: 2, x2: 90, y2: 80 }, metrics, 640);
    expect(l.y).toBeGreaterThanOrEqual(0);
  });

  it('shifts the label left when it would overflow the right edge', () => {
    const l = layoutLabel({ x1: 600, y1: 100, x2: 630, y2: 160 }, metrics, 640);
    expect(l.x + l.w).toBeLessThanOrEqual(640);
  });
});
