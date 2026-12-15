/**
 * Small, dependency-free optical flow: Shi-Tomasi corners + pyramidal
 * Lucas-Kanade tracking with a forward-backward check. Used to follow how the
 * camera pans and zooms between frames.
 */
import type { Pt } from "./geometry.js";
import type { RGBAImage } from "./teams.js";

export interface Gray {
  data: Float32Array;
  width: number;
  height: number;
}

/** Grayscale copy of an RGBA image, downscaled to `targetWidth` (box-averaged). */
export function toGray(img: RGBAImage, targetWidth: number): { gray: Gray; scale: number } {
  const scale = Math.min(1, targetWidth / img.width);
  const w = Math.max(1, Math.round(img.width * scale));
  const h = Math.max(1, Math.round(img.height * scale));
  const out = new Float32Array(w * h);
  const sx = img.width / w, sy = img.height / h;
  for (let y = 0; y < h; y++) {
    const y0 = Math.floor(y * sy), y1 = Math.max(y0 + 1, Math.floor((y + 1) * sy));
    for (let x = 0; x < w; x++) {
      const x0 = Math.floor(x * sx), x1 = Math.max(x0 + 1, Math.floor((x + 1) * sx));
      let s = 0, n = 0;
      for (let yy = y0; yy < y1; yy += 1) {
        for (let xx = x0; xx < x1; xx += 1) {
          const i = (yy * img.width + xx) * 4;
          s += 0.299 * img.data[i]! + 0.587 * img.data[i + 1]! + 0.114 * img.data[i + 2]!;
          n++;
        }
      }
      out[y * w + x] = s / n;
    }
  }
  return { gray: { data: out, width: w, height: h }, scale: w / img.width };
}

function half(g: Gray): Gray {
  const w = Math.max(1, g.width >> 1), h = Math.max(1, g.height >> 1);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = 2 * y * g.width + 2 * x;
      const r = Math.min(2 * x + 1, g.width - 1) - 2 * x;
      const d = Math.min(2 * y + 1, g.height - 1) - 2 * y;
      out[y * w + x] = (g.data[i]! + g.data[i + r]! + g.data[i + d * g.width]! + g.data[i + d * g.width + r]!) / 4;
    }
  return { data: out, width: w, height: h };
}

export function pyramid(g: Gray, levels: number): Gray[] {
  const p = [g];
  for (let l = 1; l < levels; l++) p.push(half(p[l - 1]!));
  return p;
}

function sample(g: Gray, x: number, y: number): number {
  const w = g.width, h = g.height;
  let x0 = Math.floor(x), y0 = Math.floor(y);
  const fx = x - x0, fy = y - y0;
  let x1 = x0 + 1, y1 = y0 + 1;
  if (x0 < 0) x0 = 0; else if (x0 > w - 1) x0 = w - 1;
  if (x1 < 0) x1 = 0; else if (x1 > w - 1) x1 = w - 1;
  if (y0 < 0) y0 = 0; else if (y0 > h - 1) y0 = h - 1;
  if (y1 < 0) y1 = 0; else if (y1 > h - 1) y1 = h - 1;
  const d = g.data;
  const a = d[y0 * w + x0]!, b = d[y0 * w + x1]!, c = d[y1 * w + x0]!, e = d[y1 * w + x1]!;
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy;
}

/**
 * Strong corners (Shi-Tomasi min-eigenvalue), at least `minDist` px apart.
 * `allow(x, y)` can exclude areas, e.g. players, whose motion isn't the camera's.
 */
export function goodFeatures(g: Gray, maxCorners = 300, minDist = 8, allow?: (x: number, y: number) => boolean, quality = 0.01): Pt[] {
  const { width: w, height: h, data } = g;
  const r = 2; // 5x5 window
  const score = new Float32Array(w * h);
  const ixx = new Float32Array(w * h), iyy = new Float32Array(w * h), ixy = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = (data[i + 1]! - data[i - 1]!) / 2, gy = (data[i + w]! - data[i - w]!) / 2;
      ixx[i] = gx * gx; iyy[i] = gy * gy; ixy[i] = gx * gy;
    }
  let maxScore = 0;
  const margin = r + 4;
  for (let y = margin; y < h - margin; y++)
    for (let x = margin; x < w - margin; x++) {
      let a = 0, b = 0, c = 0;
      for (let dy = -r; dy <= r; dy++)
        for (let dx = -r; dx <= r; dx++) {
          const i = (y + dy) * w + x + dx;
          a += ixx[i]!; b += ixy[i]!; c += iyy[i]!;
        }
      const s = (a + c) / 2 - Math.sqrt(((a - c) / 2) ** 2 + b * b);
      score[y * w + x] = s;
      if (s > maxScore) maxScore = s;
    }
  const cand: [number, number, number][] = [];
  const thr = Math.max(maxScore * quality, 0.5);
  for (let y = margin; y < h - margin; y++)
    for (let x = margin; x < w - margin; x++) {
      const s = score[y * w + x]!;
      if (s < thr) continue;
      // local maximum in 3x3
      let isMax = true;
      for (let dy = -1; dy <= 1 && isMax; dy++) for (let dx = -1; dx <= 1; dx++) if (score[(y + dy) * w + x + dx]! > s) { isMax = false; break; }
      if (isMax && (!allow || allow(x, y))) cand.push([s, x, y]);
    }
  cand.sort((p, q) => q[0] - p[0]);
  const cell = minDist;
  const gw = Math.ceil(w / cell), gh = Math.ceil(h / cell);
  const grid: Pt[][] = Array.from({ length: gw * gh }, () => []);
  const out: Pt[] = [];
  for (const [, x, y] of cand) {
    const gx = Math.floor(x / cell), gy = Math.floor(y / cell);
    let ok = true;
    for (let yy = Math.max(0, gy - 1); yy <= Math.min(gh - 1, gy + 1) && ok; yy++)
      for (let xx = Math.max(0, gx - 1); xx <= Math.min(gw - 1, gx + 1) && ok; xx++)
        for (const [px, py] of grid[yy * gw + xx]!) if (Math.hypot(px - x, py - y) < minDist) { ok = false; break; }
    if (!ok) continue;
    grid[gy * gw + gx]!.push([x, y]);
    out.push([x, y]);
    if (out.length >= maxCorners) break;
  }
  return out;
}

const WIN = 7; // 15x15 window
const WN = (2 * WIN + 1) ** 2;
// Scratch buffers reused for every point (allocating them per point was a hot spot).
const IX = new Float32Array(WN), IY = new Float32Array(WN), IV = new Float32Array(WN);

/** Tracks one point from pyramid P (previous frame) to Q (next frame). Null if lost. */
function lkPoint(P: Gray[], Q: Gray[], p: Pt, guess: Pt = [0, 0]): Pt | null {
  let gx = guess[0] / 2 ** (P.length - 1), gy = guess[1] / 2 ** (P.length - 1);
  for (let l = P.length - 1; l >= 0; l--) {
    const I = P[l]!, J = Q[l]!;
    const s = 2 ** l;
    const px = p[0] / s, py = p[1] / s;
    if (px < WIN || py < WIN || px > I.width - WIN - 1 || py > I.height - WIN - 1) {
      if (l === 0) return null;
      gx *= 2; gy *= 2;
      continue;
    }
    // Spatial gradient matrix over the window in I.
    let gxx = 0, gxy = 0, gyy = 0;
    const n = WN;
    let k = 0;
    for (let dy = -WIN; dy <= WIN; dy++)
      for (let dx = -WIN; dx <= WIN; dx++, k++) {
        const x = px + dx, y = py + dy;
        const ix = (sample(I, x + 1, y) - sample(I, x - 1, y)) / 2;
        const iy = (sample(I, x, y + 1) - sample(I, x, y - 1)) / 2;
        IX[k] = ix; IY[k] = iy; IV[k] = sample(I, x, y);
        gxx += ix * ix; gxy += ix * iy; gyy += iy * iy;
      }
    const det = gxx * gyy - gxy * gxy;
    if (det < 1e-3 * n) return null;
    let vx = 0, vy = 0;
    for (let it = 0; it < 12; it++) {
      let bx = 0, by = 0;
      k = 0;
      for (let dy = -WIN; dy <= WIN; dy++)
        for (let dx = -WIN; dx <= WIN; dx++, k++) {
          const diff = IV[k]! - sample(J, px + dx + gx + vx, py + dy + gy + vy);
          bx += diff * IX[k]!; by += diff * IY[k]!;
        }
      const ex = (gyy * bx - gxy * by) / det, ey = (gxx * by - gxy * bx) / det;
      vx += ex; vy += ey;
      if (Math.abs(ex) < 0.02 && Math.abs(ey) < 0.02) break;
    }
    gx += vx; gy += vy;
    if (l > 0) { gx *= 2; gy *= 2; }
  }
  const nx = p[0] + gx, ny = p[1] + gy;
  if (!Number.isFinite(nx) || nx < 0 || ny < 0 || nx >= P[0]!.width || ny >= P[0]!.height) return null;
  return [nx, ny];
}

/**
 * Tracks points from frame P to Q. Keeps only points that track back to
 * (almost) where they started, which removes most bad matches.
 */
export function trackPoints(P: Gray[], Q: Gray[], pts: Pt[], maxFbError = 1, guess?: (p: Pt) => Pt): { from: Pt[]; to: Pt[] } {
  const from: Pt[] = [], to: Pt[] = [];
  for (const p of pts) {
    const g = guess?.(p);
    const q = lkPoint(P, Q, p, g ? [g[0] - p[0], g[1] - p[1]] : [0, 0]);
    if (!q) continue;
    const back = lkPoint(Q, P, q, [p[0] - q[0], p[1] - q[1]]);
    if (!back || Math.hypot(back[0] - p[0], back[1] - p[1]) > maxFbError) continue;
    from.push(p);
    to.push(q);
  }
  return { from, to };
}
