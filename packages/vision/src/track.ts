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
  /** Number shown on the board: a slot 1..maxPlayers, reused once a track is dropped. */
  num: number;
  team: TeamId;
  x: number;
  y: number;
  vx: number;
  vy: number;
  /** Last measured position and time (velocity is measured between these, not from predictions). */
  mx: number;
  my: number;
  lastSeen: number;
  hits: number;
}

export interface TrackerOptions {
  /** Players per team on the pitch (the board's format). Numbers stay within 1..maxPlayers. */
  maxPlayers?: number;
  /** Pitch size, used to drop tracks that wander off it. */
  length?: number;
  width?: number;
  /** How long a player nobody sees stays on the board (faded) at their last position. */
  keepSeconds?: number;
  /** How long a lost player keeps moving at their last speed before stopping. */
  coastSeconds?: number;
  /** Still counts as "visible" if seen this recently (so one missed frame doesn't flicker). */
  visibleWithin?: number;
}

const MAX_SPEED = 8; // m/s, a sprint

/**
 * Links detections of one team from frame to frame.
 *
 * Built for a following camera (Veo), where most players are off screen at any moment:
 * - players keep a small number (1..maxPlayers) for as long as they're tracked;
 * - a player who comes back into view is matched to their old track ("revived"), within a radius
 *   that grows with how long they were gone;
 * - a lost player glides on briefly, then stays where last seen, fading, instead of drifting off.
 */
export class TeamTracker {
  private tracks: Track[] = [];
  private lastT: number | null = null;
  private opts: Required<TrackerOptions>;

  constructor(readonly team: TeamId, opts: TrackerOptions = {}) {
    this.opts = { maxPlayers: 11, length: 105, width: 68, keepSeconds: 30, coastSeconds: 0.7, visibleWithin: 0.6, ...opts };
  }

  setMaxPlayers(n: number) {
    this.opts.maxPlayers = Math.max(1, Math.round(n));
    if (this.tracks.length > this.opts.maxPlayers) {
      this.tracks.sort((a, b) => b.lastSeen - a.lastSeen);
      this.tracks.length = this.opts.maxPlayers;
    }
  }

  reset() {
    this.tracks = [];
    this.lastT = null;
  }

  private freeNumber(): number {
    const used = new Set(this.tracks.map((t) => t.num));
    for (let n = 1; ; n++) if (!used.has(n)) return n;
  }

  update(dets: PitchDetection[], t: number) {
    const dt = this.lastT === null ? 0 : Math.max(0, Math.min(1, t - this.lastT));
    this.lastT = t;
    const { coastSeconds, length: L, width: W } = this.opts;

    // Predict: glide for a moment after the last sighting, then stop.
    for (const tr of this.tracks) {
      const missing = t - tr.lastSeen;
      if (missing <= 0 || dt === 0) continue;
      const glide = Math.max(0, Math.min(dt, coastSeconds - (missing - dt)));
      tr.x += tr.vx * glide;
      tr.y += tr.vy * glide;
      if (missing >= coastSeconds) { tr.vx = 0; tr.vy = 0; }
    }

    // One player split into several detections: keep one per ~1 m.
    const merged: PitchDetection[] = [];
    for (const d of [...dets].sort((a, b) => b.score - a.score)) {
      if (merged.every((m) => Math.hypot(m.x - d.x, m.y - d.y) > 1)) merged.push(d);
    }

    // Match: recently seen tracks within a tight radius; lost ones within a radius that grows
    // with time missing. Fresh tracks win ties.
    const pairs: [number, number, number][] = [];
    this.tracks.forEach((tr, i) => {
      const missing = t - tr.lastSeen;
      const gate = missing < 1 ? 2 + 9 * Math.max(missing, 0.1) : Math.min(15, 2 + 4 * missing);
      merged.forEach((d, j) => {
        const dist = Math.hypot(tr.x - d.x, tr.y - d.y);
        if (dist <= gate) pairs.push([dist + Math.min(missing, 5), i, j]);
      });
    });
    pairs.sort((a, b) => a[0] - b[0]);
    const usedT = new Set<number>(), usedD = new Set<number>();
    for (const [, i, j] of pairs) {
      if (usedT.has(i) || usedD.has(j)) continue;
      usedT.add(i); usedD.add(j);
      const tr = this.tracks[i]!, d = merged[j]!;
      const span = t - tr.lastSeen;
      if (span >= 0.2 && span <= 1.5) {
        // Measured between real sightings, smoothed, capped at sprinting speed.
        const cap = (v: number) => Math.max(-MAX_SPEED, Math.min(MAX_SPEED, v));
        tr.vx = cap(0.7 * tr.vx + 0.3 * ((d.x - tr.mx) / span));
        tr.vy = cap(0.7 * tr.vy + 0.3 * ((d.y - tr.my) / span));
      } else if (span > 1.5) {
        tr.vx = 0; tr.vy = 0;
      }
      tr.x = tr.mx = d.x;
      tr.y = tr.my = d.y;
      tr.lastSeen = t;
      tr.hits++;
    }

    // New players: take the lowest free number. With a full team, reuse the number of the
    // player missing longest (most likely the same person we failed to re-identify).
    merged.forEach((d, j) => {
      if (usedD.has(j)) return;
      const fresh: Track = { num: 0, team: this.team, x: d.x, y: d.y, vx: 0, vy: 0, mx: d.x, my: d.y, lastSeen: t, hits: 1 };
      if (this.tracks.length < this.opts.maxPlayers) {
        fresh.num = this.freeNumber();
        this.tracks.push(fresh);
        return;
      }
      let oldest = -1;
      this.tracks.forEach((tr, i) => {
        if (!usedT.has(i) && t - tr.lastSeen > 1 && (oldest < 0 || tr.lastSeen < this.tracks[oldest]!.lastSeen)) oldest = i;
      });
      if (oldest >= 0) {
        fresh.num = this.tracks[oldest]!.num;
        fresh.hits = 2; // a known player coming back, not a brand-new guess
        this.tracks[oldest] = fresh;
        usedT.add(oldest);
      }
    });

    // Forget players gone too long or off the pitch (never pin them to the edge).
    this.tracks = this.tracks.filter((tr) => t - tr.lastSeen <= this.opts.keepSeconds && tr.x > -2 && tr.x < L + 2 && tr.y > -2 && tr.y < W + 2);
    // Two tracks on top of each other are one player: keep the more established one.
    this.tracks.sort((a, b) => b.hits - a.hits || b.lastSeen - a.lastSeen);
    const kept: Track[] = [];
    for (const tr of this.tracks) if (kept.every((k) => Math.hypot(k.x - tr.x, k.y - tr.y) > 1)) kept.push(tr);
    this.tracks = kept;
  }

  players(t: number, length = this.opts.length, width = this.opts.width, minHits = 2): PlayerState[] {
    const out: PlayerState[] = [];
    const { visibleWithin } = this.opts;
    for (const tr of this.tracks) {
      if (tr.hits < minHits) continue;
      const missing = Math.max(0, t - tr.lastSeen);
      const visible = missing <= visibleWithin;
      // Seen: full confidence. Off screen: fades over ~10 s but stays on the board.
      const confidence = visible ? 1 : Math.max(0.1, 0.6 * Math.exp(-(missing - visibleWithin) / 10));
      out.push({
        id: `${tr.team}${tr.num}`,
        team: tr.team,
        x: Math.min(Math.max(tr.x, 0), length),
        y: Math.min(Math.max(tr.y, 0), width),
        vx: missing < this.opts.coastSeconds ? tr.vx : 0,
        vy: missing < this.opts.coastSeconds ? tr.vy : 0,
        visible,
        confidence,
      });
    }
    return out.sort((a, b) => a.id.localeCompare(b.id, undefined, { numeric: true }));
  }
}
