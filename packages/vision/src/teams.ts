import { rng } from "./geometry.js";

export type Lab = [number, number, number];

function srgbToLinear(c: number): number {
  c /= 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** sRGB (0..255) to CIE Lab, where distances roughly match how different colors look. */
export function rgbToLab(r: number, g: number, b: number): Lab {
  const R = srgbToLinear(r), G = srgbToLinear(g), B = srgbToLinear(b);
  const X = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047;
  const Y = 0.2126 * R + 0.7152 * G + 0.0722 * B;
  const Z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883;
  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X), fy = f(Y), fz = f(Z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

export function hexToLab(hex: string): Lab {
  const h = hex.replace("#", "");
  return rgbToLab(parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16));
}

export const labDist = (a: Lab, b: Lab) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

export interface RGBAImage {
  data: Uint8ClampedArray | Uint8Array;
  width: number;
  height: number;
}

/**
 * Typical shirt color inside a player box: the median Lab color of the upper
 * body, ignoring pixels that look like grass. Null if too little shirt is visible.
 */
export function shirtColor(img: RGBAImage, box: { x: number; y: number; w: number; h: number }, grass: Lab): Lab | null {
  const x0 = Math.max(0, Math.round(box.x + box.w * 0.2));
  const x1 = Math.min(img.width, Math.round(box.x + box.w * 0.8));
  const y0 = Math.max(0, Math.round(box.y + box.h * 0.15));
  const y1 = Math.min(img.height, Math.round(box.y + box.h * 0.5));
  const L: number[] = [], A: number[] = [], B: number[] = [];
  const step = Math.max(1, Math.floor(Math.sqrt(((x1 - x0) * (y1 - y0)) / 400))); // at most ~400 samples
  for (let y = y0; y < y1; y += step) {
    for (let x = x0; x < x1; x += step) {
      const i = (y * img.width + x) * 4;
      const lab = rgbToLab(img.data[i]!, img.data[i + 1]!, img.data[i + 2]!);
      if (labDist(lab, grass) < 18) continue;
      L.push(lab[0]); A.push(lab[1]); B.push(lab[2]);
    }
  }
  if (L.length < 4) return null;
  const med = (v: number[]) => v.sort((a, b) => a - b)[v.length >> 1]!;
  return [med(L), med(A), med(B)];
}

/** k-means with k-means++ seeding. Deterministic for a given seed. */
export function kmeans(points: Lab[], k: number, seed = 3): { centers: Lab[]; labels: number[]; sizes: number[] } {
  const rand = rng(seed);
  const centers: Lab[] = [points[Math.floor(rand() * points.length)]!.slice() as Lab];
  while (centers.length < k) {
    const d2 = points.map((p) => Math.min(...centers.map((c) => labDist(p, c) ** 2)));
    const total = d2.reduce((a, b) => a + b, 0);
    let r = rand() * total;
    let idx = 0;
    while (idx < points.length - 1 && r > d2[idx]!) { r -= d2[idx]!; idx++; }
    centers.push(points[idx]!.slice() as Lab);
  }
  let labels = new Array<number>(points.length).fill(0);
  for (let it = 0; it < 50; it++) {
    const next = points.map((p) => {
      let best = 0;
      for (let c = 1; c < k; c++) if (labDist(p, centers[c]!) < labDist(p, centers[best]!)) best = c;
      return best;
    });
    const changed = next.some((l, i) => l !== labels[i]);
    labels = next;
    for (let c = 0; c < k; c++) {
      const members = points.filter((_, i) => labels[i] === c);
      if (members.length) centers[c] = [0, 1, 2].map((d) => members.reduce((s, m) => s + m[d]!, 0) / members.length) as Lab;
    }
    if (!changed && it > 0) break;
  }
  const sizes = new Array<number>(k).fill(0);
  for (const l of labels) sizes[l]!++;
  return { centers, labels, sizes };
}

/** Splits players into two teams by shirt color; the remaining group (referee etc.) is ignored. */
export class TeamClassifier {
  readonly centers: Record<"A" | "B", Lab>;
  readonly others: Lab[];

  constructor(samples: Lab[], teamAColor?: string | null) {
    const k = samples.length >= 30 ? 3 : 2;
    const { centers, sizes } = kmeans(samples, k);
    const order = sizes.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0]).map(([, i]) => i);
    let a = centers[order[0]!]!, b = centers[order[1]!]!;
    if (teamAColor) {
      const target = hexToLab(teamAColor);
      if (labDist(b, target) < labDist(a, target)) [a, b] = [b, a];
    }
    this.centers = { A: a, B: b };
    this.others = order.slice(2).map((i) => centers[i]!);
  }

  classify(color: Lab | null): "A" | "B" | null {
    if (!color) return null;
    const dA = labDist(color, this.centers.A);
    const dB = labDist(color, this.centers.B);
    const best = Math.min(dA, dB);
    if (this.others.some((c) => labDist(color, c) < best)) return null;
    return dA <= dB ? "A" : "B";
  }
}
