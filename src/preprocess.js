import { INPUT_SIZE, PAD_VALUE } from './constants.js';
import { letterboxParams } from './geometry.js';

/** Guard against absurd camera photos before rasterising. */
export const MAX_SOURCE_DIM = 4096;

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
  if (srcW > MAX_SOURCE_DIM || srcH > MAX_SOURCE_DIM) {
    throw new Error(
      `Image is ${srcW}x${srcH}, larger than the ${MAX_SOURCE_DIM}px limit. Please use a smaller photo.`
    );
  }

  const params = letterboxParams(srcW, srcH, size);

  const canvas = typeof OffscreenCanvas !== 'undefined'
    ? new OffscreenCanvas(size, size)
    : Object.assign(document.createElement('canvas'), { width: size, height: size });

  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = `rgb(${PAD_VALUE},${PAD_VALUE},${PAD_VALUE})`;
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(source, params.padX, params.padY, params.newW, params.newH);

  const imageData = ctx.getImageData(0, 0, size, size);
  return { data: imageDataToTensor(imageData, size), params };
}
