import { INPUT_SIZE } from './constants.js';

/**
 * Ultralytics-compatible letterbox parameters.
 * Scales by the smaller ratio so the whole image fits, then centres it.
 */
export function letterboxParams(srcW, srcH, size = INPUT_SIZE) {
  const scale = Math.min(size / srcW, size / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  return {
    scale,
    newW,
    newH,
    padX: Math.floor((size - newW) / 2),
    padY: Math.floor((size - newH) / 2),
    size,
    srcW,
    srcH,
  };
}

/**
 * Invert letterboxing: map a box from 640-space back to original pixels.
 * Clamped to the image, since boxes can extend into the padded region.
 */
export function toOriginalCoords(box, params) {
  const { scale, padX, padY, srcW, srcH } = params;
  const un = (v, pad) => (v - pad) / scale;
  return {
    x1: Math.min(Math.max(un(box.x1, padX), 0), srcW),
    y1: Math.min(Math.max(un(box.y1, padY), 0), srcH),
    x2: Math.min(Math.max(un(box.x2, padX), 0), srcW),
    y2: Math.min(Math.max(un(box.y2, padY), 0), srcH),
  };
}
