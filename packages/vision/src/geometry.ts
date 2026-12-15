/**
 * Homography math: 3x3 matrices (row-major, length 9) mapping 2-D points.
 * Used to map video pixels to pitch meters and to follow camera motion.
 */

export type Mat3 = number[];
export type Pt = [number, number];

export const IDENTITY: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function apply(H: Mat3, x: number, y: number): Pt {
  const w = H[6]! * x + H[7]! * y + H[8]!;
  return [(H[0]! * x + H[1]! * y + H[2]!) / w, (H[3]! * x + H[4]! * y + H[5]!) / w];
}

export function mul(A: Mat3, B: Mat3): Mat3 {
  const C = new Array<number>(9).fill(0);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) C[r * 3 + c] = A[r * 3]! * B[c]! + A[r * 3 + 1]! * B[3 + c]! + A[r * 3 + 2]! * B[6 + c]!;
  return C;
}

export function invert(m: Mat3): Mat3 {
  const [a, b, c, d, e, f, g, h, i] = m as [number, number, number, number, number, number, number, number, number];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) throw new Error("Singular matrix");
  const inv = [A, -(b * i - c * h), b * f - c * e, B, a * i - c * g, -(a * f - c * d), C, -(a * h - b * g), a * e - b * d];
  return inv.map((v) => v / det);
}

export function normalize(H: Mat3): Mat3 {
  const s = H[8]! !== 0 ? H[8]! : 1;
  return H.map((v) => v / s);
}

/** Eigen-decomposition of a symmetric matrix (Jacobi). Returns eigenvalues and column eigenvectors. */
function jacobiEigen(Ain: number[][]): { values: number[]; vectors: number[][] } {
  const n = Ain.length;
  const A = Ain.map((r) => r.slice());
  const V: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p]![q]! ** 2;
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p]![q]!;
        if (Math.abs(apq) < 1e-30) continue;
        const theta = (A[q]![q]! - A[p]![p]!) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = A[k]![p]!, akq = A[k]![q]!;
          A[k]![p] = c * akp - s * akq;
          A[k]![q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = A[p]![k]!, aqk = A[q]![k]!;
          A[p]![k] = c * apk - s * aqk;
          A[q]![k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k]![p]!, vkq = V[k]![q]!;
          V[k]![p] = c * vkp - s * vkq;
          V[k]![q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: A.map((r, i) => r[i]!), vectors: V };
}

/** Similarity transform that centers points and scales their mean distance to sqrt(2) (Hartley). */
function normalizer(pts: Pt[]): Mat3 {
  let mx = 0, my = 0;
  for (const [x, y] of pts) { mx += x; my += y; }
  mx /= pts.length; my /= pts.length;
  let d = 0;
  for (const [x, y] of pts) d += Math.hypot(x - mx, y - my);
  d /= pts.length;
  const s = d > 0 ? Math.SQRT2 / d : 1;
  return [s, 0, -s * mx, 0, s, -s * my, 0, 0, 1];
}

/**
 * Homography H with dst ≈ H·src, from 4+ point pairs (normalized DLT, least squares).
 * Optional weights downweight unreliable pairs.
 */
export function fitHomography(src: Pt[], dst: Pt[], weights?: number[]): Mat3 {
  if (src.length < 4 || src.length !== dst.length) throw new Error("Need 4+ matching points");
  const Ts = normalizer(src), Td = normalizer(dst);
  const ata = Array.from({ length: 9 }, () => new Array<number>(9).fill(0));
  for (let k = 0; k < src.length; k++) {
    const [x, y] = apply(Ts, src[k]![0], src[k]![1]);
    const [u, v] = apply(Td, dst[k]![0], dst[k]![1]);
    const w = weights ? weights[k]! : 1;
    const rows = [
      [-x, -y, -1, 0, 0, 0, u * x, u * y, u],
      [0, 0, 0, -x, -y, -1, v * x, v * y, v],
    ];
    for (const r of rows) for (let i = 0; i < 9; i++) for (let j = 0; j < 9; j++) ata[i]![j]! += w * r[i]! * r[j]!;
  }
  const { values, vectors } = jacobiEigen(ata);
  let best = 0;
  for (let i = 1; i < 9; i++) if (values[i]! < values[best]!) best = i;
  const h = vectors.map((row) => row[best]!);
  return normalize(mul(invert(Td), mul(h, Ts)));
}

/** Simple deterministic random numbers (so results are repeatable). */
export function rng(seed = 1): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export interface RansacResult {
  H: Mat3;
  inliers: boolean[];
  inlierCount: number;
}

/** Robust homography: ignores pairs that don't fit (e.g. points on moving players). */
export function ransacHomography(src: Pt[], dst: Pt[], threshold: number, iterations = 300, seed = 7): RansacResult | null {
  const n = src.length;
  if (n < 4) return null;
  const rand = rng(seed);
  let bestCount = 0;
  let bestInliers: boolean[] = [];
  for (let it = 0; it < iterations; it++) {
    const idx = new Set<number>();
    while (idx.size < 4) idx.add(Math.floor(rand() * n));
    const ids = [...idx];
    let H: Mat3;
    try {
      H = fitHomography(ids.map((i) => src[i]!), ids.map((i) => dst[i]!));
    } catch {
      continue;
    }
    const inl = new Array<boolean>(n);
    let count = 0;
    for (let i = 0; i < n; i++) {
      const [u, v] = apply(H, src[i]![0], src[i]![1]);
      const ok = Number.isFinite(u) && Math.hypot(u - dst[i]![0], v - dst[i]![1]) < threshold;
      inl[i] = ok;
      if (ok) count++;
    }
    if (count > bestCount) {
      bestCount = count;
      bestInliers = inl;
      if (count === n) break;
    }
  }
  if (bestCount < 4) return null;
  const s2: Pt[] = [], d2: Pt[] = [];
  bestInliers.forEach((ok, i) => { if (ok) { s2.push(src[i]!); d2.push(dst[i]!); } });
  const H = fitHomography(s2, d2);
  return { H, inliers: bestInliers, inlierCount: bestCount };
}

/** Least-squares similarity (scale, rotation, shift) mapping src to dst, as a Mat3. */
export function fitSimilarity(src: Pt[], dst: Pt[]): Mat3 {
  const n = src.length;
  let sx = 0, sy = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { sx += src[i]![0]; sy += src[i]![1]; dx += dst[i]![0]; dy += dst[i]![1]; }
  sx /= n; sy /= n; dx /= n; dy /= n;
  let a = 0, b = 0, ss = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i]![0] - sx, py = src[i]![1] - sy, qx = dst[i]![0] - dx, qy = dst[i]![1] - dy;
    a += px * qx + py * qy;
    b += px * qy - py * qx;
    ss += px * px + py * py;
  }
  if (ss < 1e-9) return [1, 0, dx - sx, 0, 1, dy - sy, 0, 0, 1];
  a /= ss; b /= ss;
  return [a, -b, dx - (a * sx - b * sy), b, a, dy - (b * sx + a * sy), 0, 0, 1];
}

/** RANSAC similarity: robust to points that don't move with the camera (players). */
export function ransacSimilarity(src: Pt[], dst: Pt[], threshold: number, iterations = 150, seed = 7): RansacResult | null {
  const n = src.length;
  if (n < 2) return null;
  const rand = rng(seed);
  let bestCount = 0;
  let bestInliers: boolean[] = [];
  for (let it = 0; it < iterations; it++) {
    const i = Math.floor(rand() * n), j = Math.floor(rand() * n);
    if (i === j) continue;
    const M = fitSimilarity([src[i]!, src[j]!], [dst[i]!, dst[j]!]);
    const inl = new Array<boolean>(n);
    let count = 0;
    for (let k = 0; k < n; k++) {
      const [u, v] = apply(M, src[k]![0], src[k]![1]);
      const ok = Math.hypot(u - dst[k]![0], v - dst[k]![1]) < threshold;
      inl[k] = ok;
      if (ok) count++;
    }
    if (count > bestCount) { bestCount = count; bestInliers = inl; if (count === n) break; }
  }
  if (bestCount < 2) return null;
  const s2: Pt[] = [], d2: Pt[] = [];
  bestInliers.forEach((ok, k) => { if (ok) { s2.push(src[k]!); d2.push(dst[k]!); } });
  return { H: fitSimilarity(s2, d2), inliers: bestInliers, inlierCount: bestCount };
}
