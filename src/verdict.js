import { CLASS_NAMES } from './constants.js';

/**
 * Aggregate per-lesion detections into one image-level call by
 * confidence-weighted majority vote: each surviving (post-NMS) detection
 * votes for its class with its confidence, and the winner's share of the
 * total confidence mass is reported as a percentage.
 *
 * That percentage is a VOTE SHARE, not a calibrated probability of disease —
 * the UI must not present it as one. Weighting by confidence rather than by
 * box count keeps one high-confidence lesion from being outvoted by several
 * marginal ones, which matters on images where a fragmented lesion produces
 * multiple low-confidence boxes of the wrong class.
 *
 * Returns null when there are no detections (the panels already say
 * "No disease detected" for that case).
 */
export function majorityVerdict(detections) {
  if (!detections || detections.length === 0) return null;

  const tally = new Map();
  for (const d of detections) {
    const t = tally.get(d.className) ?? { weight: 0, count: 0 };
    t.weight += d.score;
    t.count += 1;
    tally.set(d.className, t);
  }

  const total = [...tally.values()].reduce((sum, t) => sum + t.weight, 0);

  // Ties break to the class with more detections, then to training class
  // order, so the result is deterministic.
  const order = (name) => {
    const i = CLASS_NAMES.indexOf(name);
    return i === -1 ? CLASS_NAMES.length : i;
  };
  const [winner] = [...tally.entries()].sort(([an, a], [bn, b]) =>
    (b.weight - a.weight) || (b.count - a.count) || (order(an) - order(bn)));

  return {
    className: winner[0],
    share: winner[1].weight / total,
    count: winner[1].count,
    totalCount: detections.length,
  };
}

export function verdictLabel(verdict) {
  if (!verdict) return null;
  const pct = Math.round(verdict.share * 100);
  return `${verdict.className} — ${pct}% of detection confidence `
    + `(${verdict.count} of ${verdict.totalCount} detections)`;
}
