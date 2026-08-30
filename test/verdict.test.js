import { describe, it, expect } from 'vitest';
import { majorityVerdict, verdictLabel } from '../src/verdict.js';

const det = (className, score) => ({ className, score });

describe('majorityVerdict', () => {
  it('returns null when there is nothing to aggregate', () => {
    expect(majorityVerdict([])).toBeNull();
    expect(majorityVerdict(undefined)).toBeNull();
  });

  it('is unanimous on a single-class image (the letang_101 shape)', () => {
    const v = majorityVerdict(new Array(21).fill(0).map(() => det('miner', 0.5)));
    expect(v.className).toBe('miner');
    expect(v.share).toBe(1);
    expect(v.count).toBe(21);
    expect(v.totalCount).toBe(21);
  });

  it('weights votes by confidence, and the share is the winner\'s confidence mass', () => {
    const v = majorityVerdict([
      det('miner', 0.6), det('miner', 0.6),   // 1.2
      det('phoma', 0.4), det('phoma', 0.4),   // 0.8
    ]);
    expect(v.className).toBe('miner');
    expect(v.share).toBeCloseTo(1.2 / 2.0, 10);
    expect(v.count).toBe(2);
    expect(v.totalCount).toBe(4);
  });

  it('lets one confident lesion outvote several marginal boxes (the bracol_31 shape)', () => {
    // Fragmented low-confidence phoma boxes must not outvote a strong miner.
    const v = majorityVerdict([
      det('miner', 0.9),
      det('phoma', 0.2), det('phoma', 0.2), det('phoma', 0.2),
    ]);
    expect(v.className).toBe('miner');
    expect(v.share).toBeCloseTo(0.9 / 1.5, 10);
  });

  it('breaks a weight tie by detection count', () => {
    const v = majorityVerdict([
      det('rust', 0.6),
      det('cercospora', 0.3), det('cercospora', 0.3),
    ]);
    expect(v.className).toBe('cercospora');
  });

  it('breaks a full tie by training class order, deterministically', () => {
    const v = majorityVerdict([det('phoma', 0.5), det('miner', 0.5)]);
    expect(v.className).toBe('miner');   // miner precedes phoma in CLASS_NAMES
  });

  it('treats healthy as a class like any other', () => {
    const v = majorityVerdict([det('healthy', 0.97)]);
    expect(v.className).toBe('healthy');
    expect(v.share).toBe(1);
  });
});

describe('verdictLabel', () => {
  it('is null for a null verdict', () => {
    expect(verdictLabel(null)).toBeNull();
  });

  it('says vote share in counts and rounded percent, not probability', () => {
    const label = verdictLabel({
      className: 'miner', share: 0.947, count: 20, totalCount: 21,
    });
    expect(label).toBe('miner — 95% of detection confidence (20 of 21 detections)');
    expect(label).not.toMatch(/probab/i);
  });
});
