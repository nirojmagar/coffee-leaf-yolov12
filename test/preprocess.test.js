import { describe, it, expect } from 'vitest';
import { imageDataToTensor, checkSourceDimensions, MAX_SOURCE_DIM } from '../src/preprocess.js';

/** Minimal ImageData stand-in: RGBA, row-major. */
function fakeImageData(size, fill) {
  const d = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    d[i * 4 + 0] = fill[0];
    d[i * 4 + 1] = fill[1];
    d[i * 4 + 2] = fill[2];
    d[i * 4 + 3] = 255;
  }
  return { data: d, width: size, height: size };
}

describe('imageDataToTensor', () => {
  it('produces CHW float32 of the right length', () => {
    const t = imageDataToTensor(fakeImageData(4, [255, 0, 0]), 4);
    expect(t).toBeInstanceOf(Float32Array);
    expect(t.length).toBe(3 * 4 * 4);
  });

  it('normalises to [0,1] and separates channels', () => {
    const size = 2, px = size * size;
    const t = imageDataToTensor(fakeImageData(size, [255, 128, 0]), size);
    expect(t[0]).toBeCloseTo(1, 5);              // R plane
    expect(t[px]).toBeCloseTo(128 / 255, 5);     // G plane
    expect(t[2 * px]).toBeCloseTo(0, 5);         // B plane
  });

  it('writes every pixel of every plane', () => {
    const size = 3, px = size * size;
    const t = imageDataToTensor(fakeImageData(size, [10, 20, 30]), size);
    for (let i = 0; i < px; i++) {
      expect(t[i]).toBeCloseTo(10 / 255, 5);
      expect(t[px + i]).toBeCloseTo(20 / 255, 5);
      expect(t[2 * px + i]).toBeCloseTo(30 / 255, 5);
    }
  });

  it('encodes the letterbox pad value correctly', () => {
    const t = imageDataToTensor(fakeImageData(2, [114, 114, 114]), 2);
    expect(t[0]).toBeCloseTo(114 / 255, 5);
  });
});

describe('checkSourceDimensions', () => {
  it('accepts a 48-megapixel phone photo — it is downscaled, not refused', () => {
    // DESIGN_SPEC §5.2 and §9 both say downscale; §12 requires the app be
    // usable on a phone browser. The old 4096px throw refused exactly the
    // photos a phone produces (and ran after createImageBitmap had already
    // decoded the image, so it prevented no work either).
    expect(() => checkSourceDimensions(8000, 6000)).not.toThrow();
  });

  it('accepts ordinary and tiny images', () => {
    expect(() => checkSourceDimensions(512, 512)).not.toThrow();
    expect(() => checkSourceDimensions(1, 1)).not.toThrow();
  });

  it('rejects a genuinely absurd dimension', () => {
    expect(() => checkSourceDimensions(MAX_SOURCE_DIM + 1, 100)).toThrow(/limit/i);
    expect(() => checkSourceDimensions(100, MAX_SOURCE_DIM + 1)).toThrow(/limit/i);
  });

  it('rejects zero, negative and non-finite dimensions', () => {
    expect(() => checkSourceDimensions(0, 100)).toThrow(/size is unknown or zero/i);
    expect(() => checkSourceDimensions(100, 0)).toThrow(/size is unknown or zero/i);
    expect(() => checkSourceDimensions(-5, 100)).toThrow(/size is unknown or zero/i);
    expect(() => checkSourceDimensions(NaN, 100)).toThrow(/size is unknown or zero/i);
    expect(() => checkSourceDimensions(100, undefined)).toThrow(/size is unknown or zero/i);
  });
});
