/**
 * Drift correction: find the painted pitch lines in the frame and nudge the
 * camera calibration so the line model sits on top of them.
 */
import { apply, fitHomography, invert, type Mat3, type Pt } from "./geometry.js";
import { nearestOnLines } from "./pitchModel.js";
import type { RGBAImage } from "./teams.js";

export interface Box { x: number; y: number; w: number; h: number }

/**
 * Pixels that look like painted lines: bright, colorless and thin (darker grass
 * a few pixels away on both sides). Sampled on a grid of `step` px.
 */
export function linePixels(img: RGBAImage, step = 3, exclude: Box[] = [], inside?: (x: number, y: number) => boolean, maxPoints = 1500): Pt[] {
  const { width: w, height: h, data } = img;
  const lum = (x: number, y: number) => {
    const i = (y * w + x) * 4;
    return 0.299 * data[i]! + 0.587 * data[i + 1]! + 0.114 * data[i + 2]!;
  };
  const span = Math.max(3, Math.round(w / 250)); // how far "either side" is checked
  const out: Pt[] = [];
  for (let y = span; y < h - span; y += step) {
    for (let x = span; x < w - span; x += step) {
      const i = (y * w + x) * 4;
      const r = data[i]!, g = data[i + 1]!, b = data[i + 2]!;
      const v = 0.299 * r + 0.587 * g + 0.114 * b;
      if (v < 140 || Math.max(r, g, b) - Math.min(r, g, b) > 70) continue;
      const horiz = v - Math.max(lum(x - span, y), lum(x + span, y)) > 25;
      const vert = v - Math.max(lum(x, y - span), lum(x, y + span)) > 25;
      if (!horiz && !vert) continue;
      if (exclude.some((bx) => x >= bx.x - 2 && x <= bx.x + bx.w + 2 && y >= bx.y - 2 && y <= bx.y + bx.h + 2)) continue;
      if (inside && !inside(x, y)) continue;
      out.push([x, y]);
    }
  }
  if (out.length <= maxPoints) return out;
  const keep: Pt[] = [];
  const stride = out.length / maxPoints;
  for (let k = 0; k < maxPoints; k++) keep.push(out[Math.floor(k * stride)]!);
  return keep;
}

export interface RefineResult {
  H: Mat3;
  /** Share of line pixels lying within 0.5 m of a model line after refining. */
  fit: number;
  used: number;
}

/**
 * ICP-style refinement of H (image -> pitch). Anchor points from the current H
 * keep it stable when only one or two lines are visible.
 */
export function refineWithLines(H: Mat3, pixels: Pt[], lines: Pt[][], imgW: number, imgH: number, bounds?: { length: number; width: number }): RefineResult | null {
  if (pixels.length < 30) return null;
  // Anchors: image points that show the pitch. (Points near or above the horizon map to far-away
  // or meaningless pitch positions and would make every correction look like a huge jump.)
  const anchorsImg: Pt[] = [];
  // The bottom-middle of the frame always shows the ground: points on the same side of the horizon do too.
  const ground = Math.sign(H[6]! * imgW / 2 + H[7]! * imgH + H[8]!);
  for (let gy = 1; gy <= 6; gy++) {
    for (let gx = 1; gx <= 6; gx++) {
      const a: Pt = [(gx / 7) * imgW, (gy / 7) * imgH];
      const w = (H[6]! * a[0] + H[7]! * a[1] + H[8]!) * ground;
      if (w <= 0) continue;
      const q = apply(H, a[0], a[1]);
      if (!Number.isFinite(q[0])) continue;
      if (bounds && (q[0] < -3 || q[0] > bounds.length + 3 || q[1] < -3 || q[1] > bounds.width + 3)) continue;
      anchorsImg.push(a);
    }
  }
  if (anchorsImg.length < 4) return null;
  let cur = H;
  let used = 0;
  for (const maxD of [2.5, 1.5, 1.0, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]) {
    const before = cur;
    const src: Pt[] = [], dst: Pt[] = [], wts: number[] = [];
    for (const p of pixels) {
      const q = apply(cur, p[0], p[1]);
      if (!Number.isFinite(q[0])) continue;
      const near = nearestOnLines(q, lines);
      if (near.dist > maxD) continue;
      src.push(p); dst.push(near.point); wts.push(1);
    }
    used = src.length;
    if (used < 30) return null;
    const anchorW = (0.05 * used) / anchorsImg.length;
    for (const a of anchorsImg) {
      src.push(a); dst.push(apply(cur, a[0], a[1])); wts.push(anchorW);
    }
    try {
      cur = fitHomography(src, dst, wts);
    } catch {
      return null;
    }
    // Settled: the anchors moved less than 2 cm this round.
    if (maxD === 0.5 && anchorsImg.every((a) => { const p = apply(before, a[0], a[1]), q = apply(cur, a[0], a[1]); return Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.02; })) break;
  }
  // Reject jumps: refinement should only ever be a small correction.
  for (const a of anchorsImg) {
    const p0 = apply(H, a[0], a[1]), p1 = apply(cur, a[0], a[1]);
    if (!Number.isFinite(p1[0]) || Math.hypot(p0[0] - p1[0], p0[1] - p1[1]) > 5) return null;
  }
  try { invert(cur); } catch { return null; }
  let close = 0;
  for (const p of pixels) {
    const q = apply(cur, p[0], p[1]);
    if (nearestOnLines(q, lines).dist < 0.5) close++;
  }
  return { H: cur, fit: close / pixels.length, used };
}
