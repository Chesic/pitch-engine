import type { PitchSnapshot, PlayerState } from "./types.js";

export interface TimedSnapshot {
  t: number;
  snap: PitchSnapshot;
}

export interface SnapshotAtOptions {
  /** Moments further apart than this (s) are not blended; the nearer one is used. */
  maxGap?: number;
  /** How far (s) before the first / after the last moment still counts as covered. */
  maxOutside?: number;
}

export interface SnapshotAtResult {
  /** The position at time t, or null when t is not covered by any moment. */
  snap: PitchSnapshot | null;
  /** Index (into the sorted array) of the moment nearest to t, or -1. */
  index: number;
  mode: "interpolated" | "nearest" | "none";
}

const lerp = (a: number, b: number, f: number) => a + (b - a) * f;

/**
 * The position at video time `t`, blended from the two moments around it.
 * `moments` must be sorted by `t` (ascending). Pure: inputs are not modified.
 */
export function snapshotAt(moments: readonly TimedSnapshot[], t: number, opts: SnapshotAtOptions = {}): SnapshotAtResult {
  const maxGap = opts.maxGap ?? 3;
  const maxOutside = opts.maxOutside ?? 2;
  const n = moments.length;
  if (n === 0) return { snap: null, index: -1, mode: "none" };

  const first = moments[0]!;
  const last = moments[n - 1]!;
  if (t < first.t - maxOutside || t > last.t + maxOutside) return { snap: null, index: -1, mode: "none" };
  if (t <= first.t) return { snap: { ...first.snap, t }, index: 0, mode: "nearest" };
  if (t >= last.t) return { snap: { ...last.snap, t }, index: n - 1, mode: "nearest" };

  // Binary search: last moment with time <= t.
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (moments[mid]!.t <= t) lo = mid;
    else hi = mid;
  }
  const a = moments[lo]!;
  const b = moments[hi]!;
  const span = b.t - a.t;
  const f = span > 0 ? (t - a.t) / span : 0;
  const nearIdx = f < 0.5 ? lo : hi;
  const near = f < 0.5 ? a : b;

  if (span > maxGap || span <= 0) return { snap: { ...near.snap, t }, index: nearIdx, mode: "nearest" };

  const bById = new Map(b.snap.players.map((p) => [p.id, p]));
  const aIds = new Set(a.snap.players.map((p) => p.id));
  const players: PlayerState[] = [];
  for (const pa of a.snap.players) {
    const pb = bById.get(pa.id);
    if (!pb) {
      if (f < 0.5) players.push(pa);
      continue;
    }
    players.push({
      ...(f < 0.5 ? pa : pb),
      x: lerp(pa.x, pb.x, f),
      y: lerp(pa.y, pb.y, f),
      vx: lerp(pa.vx, pb.vx, f),
      vy: lerp(pa.vy, pb.vy, f),
      confidence: lerp(pa.confidence, pb.confidence, f),
    });
  }
  if (f >= 0.5) for (const pb of b.snap.players) if (!aIds.has(pb.id)) players.push(pb);

  const ball = {
    ...near.snap.ball,
    x: lerp(a.snap.ball.x, b.snap.ball.x, f),
    y: lerp(a.snap.ball.y, b.snap.ball.y, f),
  };
  return { snap: { ...near.snap, t, players, ball }, index: nearIdx, mode: "interpolated" };
}
