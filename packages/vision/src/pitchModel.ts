import type { Pt } from "./geometry.js";

/**
 * Pitch markings in meters for a pitch of the given size. Box sizes match the
 * board's drawing: full size on a 105 m pitch, scaled down on smaller pitches.
 * x runs along the length (0 = left goal line), y across (0 = far touchline).
 */
export interface PitchGeometry {
  length: number;
  width: number;
  boxDepth: number;
  boxWidth: number;
  sixDepth: number;
  sixWidth: number;
  circle: number;
  spot: number;
}

export function pitchGeometry(length: number, width: number): PitchGeometry {
  const s = Math.min(1, length / 105);
  return {
    length,
    width,
    boxDepth: 16.5 * s,
    boxWidth: Math.min(40.32 * s, width * 0.7),
    sixDepth: 5.5 * s,
    sixWidth: Math.min(18.32 * s, width * 0.4),
    circle: 9.15 * s,
    spot: 11 * s,
  };
}

export interface Landmark {
  id: string;
  label: string;
  pos: Pt;
}

/** Points a user can click to calibrate the camera. */
export function landmarks(length: number, width: number): Landmark[] {
  const g = pitchGeometry(length, width);
  const L = length, W = width, cy = W / 2;
  const out: Landmark[] = [
    { id: "corner-fl", label: "Corner: far-left", pos: [0, 0] },
    { id: "corner-fr", label: "Corner: far-right", pos: [L, 0] },
    { id: "corner-nr", label: "Corner: near-right", pos: [L, W] },
    { id: "corner-nl", label: "Corner: near-left", pos: [0, W] },
    { id: "half-far", label: "Halfway line: far end", pos: [L / 2, 0] },
    { id: "half-near", label: "Halfway line: near end", pos: [L / 2, W] },
    { id: "center", label: "Center spot", pos: [L / 2, cy] },
    { id: "circle-far", label: "Center circle: far point", pos: [L / 2, cy - g.circle] },
    { id: "circle-near", label: "Center circle: near point", pos: [L / 2, cy + g.circle] },
  ];
  for (const [side, x0, dir] of [["left", 0, 1], ["right", L, -1]] as const) {
    const name = side === "left" ? "Left" : "Right";
    out.push(
      { id: `box-${side}-gl-far`, label: `${name} penalty box: goal-line far corner`, pos: [x0, cy - g.boxWidth / 2] },
      { id: `box-${side}-gl-near`, label: `${name} penalty box: goal-line near corner`, pos: [x0, cy + g.boxWidth / 2] },
      { id: `box-${side}-far`, label: `${name} penalty box: front far corner`, pos: [x0 + dir * g.boxDepth, cy - g.boxWidth / 2] },
      { id: `box-${side}-near`, label: `${name} penalty box: front near corner`, pos: [x0 + dir * g.boxDepth, cy + g.boxWidth / 2] },
      { id: `six-${side}-far`, label: `${name} 6-yard box: front far corner`, pos: [x0 + dir * g.sixDepth, cy - g.sixWidth / 2] },
      { id: `six-${side}-near`, label: `${name} 6-yard box: front near corner`, pos: [x0 + dir * g.sixDepth, cy + g.sixWidth / 2] },
      { id: `spot-${side}`, label: `${name} penalty spot`, pos: [x0 + dir * g.spot, cy] },
    );
  }
  return out;
}

/** All pitch lines as polylines (the center circle as a 48-gon), for drawing and line fitting. */
export function lineModel(length: number, width: number): Pt[][] {
  const g = pitchGeometry(length, width);
  const L = length, W = width, cy = W / 2;
  const lines: Pt[][] = [
    [[0, 0], [L, 0], [L, W], [0, W], [0, 0]],
    [[L / 2, 0], [L / 2, W]],
  ];
  for (const [x0, dir] of [[0, 1], [L, -1]] as const) {
    lines.push([[x0, cy - g.boxWidth / 2], [x0 + dir * g.boxDepth, cy - g.boxWidth / 2], [x0 + dir * g.boxDepth, cy + g.boxWidth / 2], [x0, cy + g.boxWidth / 2]]);
    lines.push([[x0, cy - g.sixWidth / 2], [x0 + dir * g.sixDepth, cy - g.sixWidth / 2], [x0 + dir * g.sixDepth, cy + g.sixWidth / 2], [x0, cy + g.sixWidth / 2]]);
  }
  const circle: Pt[] = [];
  for (let k = 0; k <= 48; k++) {
    const a = (k / 48) * 2 * Math.PI;
    circle.push([L / 2 + g.circle * Math.cos(a), cy + g.circle * Math.sin(a)]);
  }
  lines.push(circle);
  return lines;
}

/** Closest point on any pitch line to p, and its distance. */
export function nearestOnLines(p: Pt, lines: Pt[][]): { point: Pt; dist: number } {
  let best: Pt = [0, 0];
  let bestD = Infinity;
  for (const poly of lines) {
    for (let i = 0; i + 1 < poly.length; i++) {
      const [ax, ay] = poly[i]!;
      const [bx, by] = poly[i + 1]!;
      const dx = bx - ax, dy = by - ay;
      const len2 = dx * dx + dy * dy;
      const t = len2 > 0 ? Math.max(0, Math.min(1, ((p[0] - ax) * dx + (p[1] - ay) * dy) / len2)) : 0;
      const qx = ax + t * dx, qy = ay + t * dy;
      const d = Math.hypot(p[0] - qx, p[1] - qy);
      if (d < bestD) {
        bestD = d;
        best = [qx, qy];
      }
    }
  }
  return { point: best, dist: bestD };
}
