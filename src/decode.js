import {
  CLASS_NAMES, NUM_ANCHORS, NUM_COORDS,
  CONF_THRESHOLD, IOU_THRESHOLD,
} from './constants.js';
import { toOriginalCoords } from './geometry.js';

export function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter === 0) return 0;
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / (areaA + areaB - inter);
}

/** Greedy NMS, applied independently within each class. */
export function nms(detections, iouThreshold = IOU_THRESHOLD) {
  const sorted = [...detections].sort((p, q) => q.score - p.score);
  const keep = [];
  for (const cand of sorted) {
    let suppressed = false;
    for (const kept of keep) {
      if (kept.classId !== cand.classId) continue;
      if (iou(cand, kept) > iouThreshold) { suppressed = true; break; }
    }
    if (!suppressed) keep.push(cand);
  }
  return keep;
}

/**
 * Decode a (1, 4+nc, 8400) YOLO output tensor into detections in ORIGINAL
 * image coordinates.
 *
 * Layout: data[channel * numAnchors + anchorIndex].
 * Channels 0..3 = cx, cy, w, h (in letterboxed 640-space).
 * Channels 4..  = per-class scores.
 */
export function decodeOutput(data, dims, params, opts = {}) {
  const confThreshold = opts.confThreshold ?? CONF_THRESHOLD;
  const iouThreshold = opts.iouThreshold ?? IOU_THRESHOLD;

  const numAnchors = dims[2] ?? NUM_ANCHORS;
  const numClasses = (dims[1] ?? 9) - NUM_COORDS;

  const raw = [];
  for (let i = 0; i < numAnchors; i++) {
    let bestScore = -Infinity;
    let bestClass = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(NUM_COORDS + c) * numAnchors + i];
      if (s > bestScore) { bestScore = s; bestClass = c; }
    }
    if (bestScore < confThreshold) continue;

    const cx = data[0 * numAnchors + i];
    const cy = data[1 * numAnchors + i];
    const w = data[2 * numAnchors + i];
    const h = data[3 * numAnchors + i];

    raw.push({
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2,
      score: bestScore,
      classId: bestClass,
      className: CLASS_NAMES[bestClass] ?? `class_${bestClass}`,
    });
  }

  // NMS FIRST, in 640-space; map and clamp only the survivors. Ultralytics
  // runs NMS on model-space boxes and clips afterwards, and the order matters:
  // the uniform letterbox scale preserves IoU, but the clamp does not. Two
  // lesions at the frame edge share the region that clipping removes, so
  // clipping first inflates their IoU and suppresses a box the Python
  // reference keeps.
  return nms(raw, iouThreshold).map((det) => ({
    ...det,
    ...toOriginalCoords(det, params),
  }));
}
