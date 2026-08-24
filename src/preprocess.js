import { INPUT_SIZE, PAD_VALUE } from './constants.js';
import { letterboxParams } from './geometry.js';

/**
 * Sanity limit only — NOT a usable-photo limit. A 48-megapixel phone photo is
 * 8000x6000 and must simply be downscaled (DESIGN_SPEC §5.2, §9), which
 * drawImage already does. This exists to catch a source that is broken or
 * absurd enough that rasterising it would fail anyway.
 */
export const MAX_SOURCE_DIM = 20000;

/**
 * Throw only for input no browser could sensibly rasterise: a missing or
 * non-finite dimension, or one beyond MAX_SOURCE_DIM. Everything else is
 * downscaled by drawImage, so large photos are accepted, not refused.
 */
export function checkSourceDimensions(srcW, srcH) {
  if (!Number.isFinite(srcW) || !Number.isFinite(srcH) || srcW <= 0 || srcH <= 0) {
    throw new Error('That image could not be read — its size is unknown or zero. Please try another photo.');
  }
  if (srcW > MAX_SOURCE_DIM || srcH > MAX_SOURCE_DIM) {
    throw new Error(
      `Image is ${srcW}x${srcH}, beyond the ${MAX_SOURCE_DIM}px limit this app can rasterise. Please use a smaller photo.`
    );
  }
}

/**
 * RGBA ImageData -> planar CHW Float32Array normalised to [0,1].
 * Pure: no browser APIs, so this is unit-testable in Node.
 */
export function imageDataToTensor(imageData, size = INPUT_SIZE) {
  const { data } = imageData;
  const px = size * size;
  const out = new Float32Array(3 * px);
  for (let i = 0; i < px; i++) {
    out[i]          = data[i * 4]     / 255;
    out[px + i]     = data[i * 4 + 1] / 255;
    out[2 * px + i] = data[i * 4 + 2] / 255;
  }
  return out;
}

/**
 * Letterbox an image source into a model-ready tensor.
 * Browser-only: uses OffscreenCanvas / canvas.
 */
export function preprocessImage(source, size = INPUT_SIZE) {
  const srcW = source.width;
  const srcH = source.height;
  checkSourceDimensions(srcW, srcH);

  const params = letterboxParams(srcW, srcH, size);

  const canvas = typeof OffscreenCanvas !== 'undefined'
    ? new OffscreenCanvas(size, size)
    : Object.assign(document.createElement('canvas'), { width: size, height: size });

  // drawImage below scales the source to newW x newH, so an arbitrarily large
  // photo is downscaled here rather than rejected — the old 4096px throw also
  // ran AFTER createImageBitmap had already decoded the image, so it prevented
  // no work while breaking the "usable on a phone browser" criterion (§12).
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = `rgb(${PAD_VALUE},${PAD_VALUE},${PAD_VALUE})`;
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(source, params.padX, params.padY, params.newW, params.newH);

  const imageData = ctx.getImageData(0, 0, size, size);
  return { data: imageDataToTensor(imageData, size), params };
}
