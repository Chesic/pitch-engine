/**
 * Drift correction: find the painted pitch lines in the frame and nudge the
 * camera calibration so the line model sits on top of them.
 */
import { apply, fitHomography, invert, mul, type Mat3, type Pt } from "./geometry.js";
import type { LineIndex } from "./pitchModel.js";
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

/** Share of line pixels that land within `tol` meters of a pitch line under H. */
export function lineFit(H: Mat3, pixels: Pt[], index: LineIndex, tol = 0.5): number {
  if (!pixels.length) return 0;
  let close = 0;
  for (const p of pixels) {
    const w = H[6]! * p[0] + H[7]! * p[1] + H[8]!;
    const x = (H[0]! * p[0] + H[1]! * p[1] + H[2]!) / w, y = (H[3]! * p[0] + H[4]! * p[1] + H[5]!) / w;
    if (index.distance(x, y) < tol) close++;
  }
  return close / pixels.length;
}

/** Image points that show the pitch under H (not sky, not far beyond the touchlines). */
function groundAnchors(H: Mat3, imgW: number, imgH: number, index: LineIndex): Pt[] {
  const out: Pt[] = [];
  // The bottom-middle of the frame always shows the ground: points on the same side of the horizon do too.
  const ground = Math.sign(H[6]! * imgW / 2 + H[7]! * imgH + H[8]!);
  for (let gy = 1; gy <= 6; gy++) {
    for (let gx = 1; gx <= 6; gx++) {
      const a: Pt = [(gx / 7) * imgW, (gy / 7) * imgH];
      if ((H[6]! * a[0] + H[7]! * a[1] + H[8]!) * ground <= 0) continue;
      const q = apply(H, a[0], a[1]);
      if (!Number.isFinite(q[0]) || q[0] < -3 || q[0] > index.length + 3 || q[1] < -3 || q[1] > index.width + 3) continue;
      out.push(a);
    }
  }
  return out;
}

/** How far (meters) any ground anchor moves between H0 and H1. */
function maxShift(H0: Mat3, H1: Mat3, anchors: Pt[]): number {
  let m = 0;
  for (const a of anchors) {
    const p0 = apply(H0, a[0], a[1]), p1 = apply(H1, a[0], a[1]);
    const d = Math.hypot(p0[0] - p1[0], p0[1] - p1[1]);
    if (!Number.isFinite(d)) return Infinity;
    m = Math.max(m, d);
  }
  return m;
}

/**
 * ICP-style refinement of H (image -> pitch). Anchor points from the current H
 * keep it stable when only one or two lines are visible.
 * `maxJump`: reject results that move the visible pitch more than this many meters.
 */
export function refineWithLines(H: Mat3, pixels: Pt[], index: LineIndex, imgW: number, imgH: number, maxJump = 5): RefineResult | null {
  if (pixels.length < 30) return null;
  const anchorsImg = groundAnchors(H, imgW, imgH, index);
  if (anchorsImg.length < 4) return null;
  let cur = H;
  let used = 0;
  for (const maxD of [2.5, 1.5, 1.0, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]) {
    const before = cur;
    const src: Pt[] = [], dst: Pt[] = [], wts: number[] = [];
    for (const p of pixels) {
      const q = apply(cur, p[0], p[1]);
      if (!Number.isFinite(q[0])) continue;
      const near = index.nearest(q[0], q[1]);
      if (!near || near.dist > maxD) continue;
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
    if (maxD === 0.5 && maxShift(before, cur, anchorsImg) < 0.02) break;
  }
  // Reject jumps: refinement should only ever be a correction.
  if (maxShift(H, cur, anchorsImg) > maxJump) return null;
  try { invert(cur); } catch { return null; }
  return { H: cur, fit: lineFit(cur, pixels, index), used };
}

/**
 * Wide-capture re-lock: tries the camera panned/zoomed a little either way (in the image) and
 * keeps the one where the most line pixels fall on pitch lines. Recovers drift of several
 * meters that ICP alone can't pull back. Returns the best start for refineWithLines.
 */
export function coarseRelock(H: Mat3, pixels: Pt[], index: LineIndex, imgW: number, imgH: number): { H: Mat3; fit: number } {
  const sub: Pt[] = [];
  const stride = Math.max(1, Math.floor(pixels.length / 400));
  for (let i = 0; i < pixels.length; i += stride) sub.push(pixels[i]!);
  let best = { H, fit: lineFit(H, sub, index, 0.7) };
  const cx = imgW / 2, cy = imgH / 2;
  for (const s of [0.88, 0.92, 0.96, 1, 1.04, 1.08, 1.12]) {
    for (let dx = -0.15; dx <= 0.1501; dx += 0.025) {
      for (let dy = -0.1; dy <= 0.1001; dy += 0.025) {
        if (s === 1 && Math.abs(dx) < 1e-9 && Math.abs(dy) < 1e-9) continue;
        // T maps the current image to where the same pitch point appeared under H.
        const T: Mat3 = [s, 0, cx - s * cx + dx * imgW, 0, s, cy - s * cy + dy * imgH, 0, 0, 1];
        const cand = mul(H, T);
        const fit = lineFit(cand, sub, index, 0.7);
        if (fit > best.fit) best = { H: cand, fit };
      }
    }
  }
  return best;
}
