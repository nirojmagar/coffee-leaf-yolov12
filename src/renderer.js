import { CLASS_COLORS } from './constants.js';

const PAD = 4;
const LINE = 2;

export function labelText(det) {
  return `${det.className} ${Math.round(det.score * 100)}%`;
}

/** Position a label so it stays inside the canvas. */
export function layoutLabel(det, metrics, canvasW) {
  const w = metrics.width + PAD * 2;
  const h = metrics.height + PAD * 2;
  let x = det.x1;
  let y = det.y1 - h;
  if (y < 0) y = det.y1;                       // flip inside the box
  if (x + w > canvasW) x = Math.max(0, canvasW - w);
  return { x, y, w, h, textY: y + h - PAD };
}

export function drawDetections(canvas, source, detections) {
  const ctx = canvas.getContext('2d');
  canvas.width = source.width;
  canvas.height = source.height;

  ctx.drawImage(source, 0, 0);
  ctx.lineWidth = Math.max(LINE, Math.round(source.width / 320));
  ctx.font = `${Math.max(12, Math.round(source.width / 40))}px system-ui, sans-serif`;
  ctx.textBaseline = 'alphabetic';

  for (const det of detections) {
    const color = CLASS_COLORS[det.className] ?? '#888888';
    ctx.strokeStyle = color;
    ctx.strokeRect(det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1);

    const text = labelText(det);
    const m = ctx.measureText(text);
    const l = layoutLabel(det, { width: m.width, height: parseInt(ctx.font, 10) }, canvas.width);

    ctx.fillStyle = color;
    ctx.fillRect(l.x, l.y, l.w, l.h);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(text, l.x + PAD, l.textY);
  }
}
