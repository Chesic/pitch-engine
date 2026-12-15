import type { PlayerState, TeamId } from "@pitch-engine/engine";

/** A player seen in one frame, already mapped to pitch meters. */
export interface PitchDetection {
  x: number;
  y: number;
  team: TeamId;
  /** Detector score 0..1. */
  score: number;
}

interface Track {
  id: string;
  team: TeamId;
  x: number;
  y: number;
  vx: number;
  vy: number;
  lastSeen: number;
  hits: number;
}

/**
 * Links detections of one team from frame to frame (port of TeamTracker in
 * tracker/track.py). Players who leave the camera's view keep a predicted
 * position whose confidence fades, which the engine understands.
 */
export class TeamTracker {
  private tracks: Track[] = [];
  private nextId = 1;
  private lastT: number | null = null;

  constructor(readonly team: TeamId, readonly maxMissing = 4, readonly fadeSeconds = 1.5) {}

  reset() {
    this.tracks = [];
    this.lastT = null;
  }

  update(dets: PitchDetection[], t: number) {
    const dt = this.lastT === null ? 0 : Math.max(0, Math.min(1, t - this.lastT));
    this.lastT = t;
    for (const tr of this.tracks) {
      tr.x += tr.vx * dt;
      tr.y += tr.vy * dt;
      if (t - tr.lastSeen > 0.5) { tr.vx *= 0.8; tr.vy *= 0.8; }
    }
    // One player split into several detections: keep one per ~1 m.
    const merged: PitchDetection[] = [];
    for (const d of [...dets].sort((a, b) => b.score - a.score)) {
      if (merged.every((m) => Math.hypot(m.x - d.x, m.y - d.y) > 1)) merged.push(d);
    }
    const gate = 2 + 9 * Math.max(dt, 0.1);
    const pairs: [number, number, number][] = [];
    this.tracks.forEach((tr, i) => merged.forEach((d, j) => {
      const dist = Math.hypot(tr.x - d.x, tr.y - d.y);
      if (dist <= gate) pairs.push([dist, i, j]);
    }));
    pairs.sort((a, b) => a[0] - b[0]);
    const usedT = new Set<number>(), usedD = new Set<number>();
    for (const [, i, j] of pairs) {
      if (usedT.has(i) || usedD.has(j)) continue;
      usedT.add(i); usedD.add(j);
      const tr = this.tracks[i]!, d = merged[j]!;
      const span = Math.max(dt, t - tr.lastSeen, 1e-3);
      const vx = (d.x - tr.x) / span, vy = (d.y - tr.y) / span;
      // Velocity from the (predicted) position: smoothed, capped at sprinting speed.
      const cap = (v: number) => Math.max(-10, Math.min(10, v));
      tr.vx = cap(0.5 * tr.vx + 0.5 * (vx + tr.vx));
      tr.vy = cap(0.5 * tr.vy + 0.5 * (vy + tr.vy));
      tr.x = d.x; tr.y = d.y;
      tr.lastSeen = t;
      tr.hits++;
    }
    merged.forEach((d, j) => {
      if (!usedD.has(j)) this.tracks.push({ id: `${this.team}${this.nextId++}`, team: this.team, x: d.x, y: d.y, vx: 0, vy: 0, lastSeen: t, hits: 1 });
    });
    this.tracks = this.tracks.filter((tr) => t - tr.lastSeen <= this.maxMissing);
    // Merge tracks that ended up on top of each other: keep the more established one.
    this.tracks.sort((a, b) => b.hits - a.hits);
    const kept: Track[] = [];
    for (const tr of this.tracks) if (kept.every((k) => Math.hypot(k.x - tr.x, k.y - tr.y) > 1)) kept.push(tr);
    this.tracks = kept;
  }

  players(t: number, length: number, width: number, minHits = 3): PlayerState[] {
    const out: PlayerState[] = [];
    for (const tr of this.tracks) {
      if (tr.hits < minHits) continue;
      const missing = t - tr.lastSeen;
      const confidence = missing < 1e-6 ? 1 : Math.exp(-missing / this.fadeSeconds);
      if (confidence < 0.15) continue;
      out.push({
        id: tr.id,
        team: tr.team,
        x: Math.min(Math.max(tr.x, 0), length),
        y: Math.min(Math.max(tr.y, 0), width),
        vx: tr.vx,
        vy: tr.vy,
        visible: missing < 1e-6,
        confidence,
      });
    }
    return out;
  }
}
