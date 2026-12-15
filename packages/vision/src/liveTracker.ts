/**
 * Turns detections (already mapped through the camera's H) into PitchSnapshots:
 * learns the team colors, keeps each team's tracks with stable numbers, finds the ball
 * and works out who attacks which way. Cheap: runs on the page's main thread.
 */
import type { PitchSnapshot, PlayerState, TeamId } from "@pitch-engine/engine";
import type { CameraState } from "./camera.js";
import type { Detection } from "./detect.js";
import { apply, type Mat3 } from "./geometry.js";
import { rgbToLab, TeamClassifier, type Lab, type RGBAImage } from "./teams.js";
import { TeamTracker } from "./track.js";

/** A detection plus its shirt color (null for the ball or when no color could be read). */
export interface ColoredDetection extends Detection {
  color: Lab | null;
}

export interface FrameBox extends Detection {
  team: TeamId | null;
}

export interface FrameResult {
  snapshot: PitchSnapshot | null;
  /** Image -> pitch mapping for this frame, for drawing the overlay. */
  H: Mat3 | null;
  boxes: FrameBox[];
  status: {
    phase: "needs-calibration" | "learning-teams" | "tracking";
    camera: CameraState;
    lineFit: number | null;
    players: number;
    message: string;
  };
}

export interface LiveTrackerOptions {
  length: number;
  width: number;
  teamAColor?: string | null;
  /** Players per team (5, 7, 9 or 11): numbers run 1..perTeam. */
  perTeam?: number;
}

const LEARN_SAMPLES = 60;
const LEARN_SECONDS = 3;

/** Median grass color on the pitch, given a calibration. */
export function estimateGrass(frame: RGBAImage, H: Mat3, length: number, width: number, fallback: Lab = [50, -40, 30]): Lab {
  const L: number[] = [], A: number[] = [], B: number[] = [];
  const step = Math.max(4, Math.round(frame.width / 120));
  for (let y = 0; y < frame.height; y += step)
    for (let x = 0; x < frame.width; x += step) {
      const [px, py] = apply(H, x, y);
      if (!(px > 1 && px < length - 1 && py > 1 && py < width - 1)) continue;
      const i = (y * frame.width + x) * 4;
      const lab = rgbToLab(frame.data[i]!, frame.data[i + 1]!, frame.data[i + 2]!);
      L.push(lab[0]); A.push(lab[1]); B.push(lab[2]);
    }
  if (L.length < 10) return fallback;
  const med = (v: number[]) => v.sort((a, b) => a - b)[v.length >> 1]!;
  return [med(L), med(A), med(B)];
}

export class LiveTracker {
  private samples: Lab[] = [];
  private learnStart: number | null = null;
  private teams: TeamClassifier | null = null;
  private trackers: Record<TeamId, TeamTracker>;
  private ball: { x: number; y: number; t: number } | null = null;
  private meanX = { A: 0, B: 0, n: 0 };
  private attackOverride: 1 | -1 | null = null;
  private lastT: number | null = null;

  constructor(private opts: LiveTrackerOptions) {
    const o = { maxPlayers: opts.perTeam ?? 11, length: opts.length, width: opts.width };
    this.trackers = { A: new TeamTracker("A", o), B: new TeamTracker("B", o) };
  }

  get length() { return this.opts.length; }
  get width() { return this.opts.width; }

  setPerTeam(n: number) {
    this.opts.perTeam = n;
    this.trackers.A.setMaxPlayers(n);
    this.trackers.B.setMaxPlayers(n);
  }

  /** Team A's attacking direction: +1 to the right, -1 left, null = work it out. */
  setAttack(dirA: 1 | -1 | null) {
    this.attackOverride = dirA;
  }

  setTeamAColor(hex: string | null) {
    this.opts.teamAColor = hex;
    if (this.samples.length >= 10) this.teams = new TeamClassifier(this.samples, hex);
  }

  /** Forget the team colors (e.g. if they were learned from a bad stretch). */
  relearnTeams() {
    this.teams = null;
    this.samples = [];
    this.learnStart = null;
  }

  /** Forget where everyone is (new calibration, or a jump in the video). Team colors are kept. */
  resetTracks() {
    this.trackers.A.reset();
    this.trackers.B.reset();
    this.ball = null;
    this.lastT = null;
  }

  /**
   * One analyzed frame: detections in frame pixels, the camera's H at that frame's time and how sure
   * the camera is. While the camera isn't sure, positions are not updated (they'd be wrong) and
   * everyone is shown as less certain.
   */
  update(dets: ColoredDetection[], H: Mat3, t: number, camState: CameraState, lineFit: number | null): FrameResult {
    const { length: Lp, width: Wp } = this.opts;
    // Seeking: going back, or jumping ahead, makes old tracks meaningless.
    if (this.lastT !== null && (t < this.lastT - 0.25 || t > this.lastT + 5)) this.resetTracks();
    this.lastT = t;

    const inside = (x: number, y: number) => {
      const [px, py] = apply(H, x, y);
      return px > -3 && px < Lp + 3 && py > -3 && py < Wp + 3;
    };
    const persons = dets.filter((d) => d.cls === "person");
    const boxes: FrameBox[] = [];
    const learning = !this.teams;
    if (learning && this.learnStart === null) this.learnStart = t;
    const byTeam: Record<TeamId, { x: number; y: number; team: TeamId; score: number }[]> = { A: [], B: [] };
    for (const d of persons) {
      const { color, ...box } = d;
      const fx = d.x + d.w / 2, fy = d.y + d.h;
      if (!inside(fx, fy)) continue;
      if (learning) {
        if (color) this.samples.push(color);
        boxes.push({ ...box, team: null });
        continue;
      }
      const team = this.teams!.classify(color);
      boxes.push({ ...box, team });
      if (!team) continue;
      const [px, py] = apply(H, fx, fy);
      byTeam[team].push({ x: px, y: py, team, score: d.score });
    }
    const ballDets = dets.filter((d) => d.cls === "ball");
    for (const { color: _c, ...b } of ballDets) boxes.push({ ...b, team: null });

    if (learning) {
      if (this.samples.length >= LEARN_SAMPLES && t - this.learnStart! >= LEARN_SECONDS) {
        this.teams = new TeamClassifier(this.samples, this.opts.teamAColor);
      }
      return {
        snapshot: null, H, boxes,
        status: { phase: "learning-teams", camera: camState, lineFit, players: persons.length, message: `Learning team colors… (${this.samples.length}/${LEARN_SAMPLES})` },
      };
    }

    const sure = camState === "ok";
    if (sure) {
      this.trackers.A.update(byTeam.A, t);
      this.trackers.B.update(byTeam.B, t);
      for (const team of ["A", "B"] as const) {
        if (!byTeam[team].length) continue;
        this.meanX[team] += byTeam[team].reduce((s, p) => s + p.x, 0) / byTeam[team].length;
      }
      this.meanX.n++;

      // Ball: the detection nearest the last ball position, mapped to the pitch.
      const balls = ballDets.map((d) => {
        const [x, y] = apply(H, d.x + d.w / 2, d.y + d.h);
        return { x, y, score: d.score };
      }).filter((b) => b.x > -2 && b.x < Lp + 2 && b.y > -2 && b.y < Wp + 2);
      if (balls.length) {
        const prev = this.ball;
        balls.sort((a, b) => (prev ? Math.hypot(a.x - prev.x, a.y - prev.y) - Math.hypot(b.x - prev.x, b.y - prev.y) : b.score - a.score));
        this.ball = { x: balls[0]!.x, y: balls[0]!.y, t };
      }
    }

    let players: PlayerState[] = [...this.trackers.A.players(t, Lp, Wp), ...this.trackers.B.players(t, Lp, Wp)];
    if (!sure) players = players.map((p) => ({ ...p, visible: false, confidence: p.confidence * 0.5 }));
    const aRight = this.attackOverride !== null ? this.attackOverride === 1 : this.meanX.n === 0 ? true : this.meanX.A <= this.meanX.B;
    const attack = { A: aRight ? 1 : -1, B: aRight ? -1 : 1 } as const;
    for (const team of ["A", "B"] as const) {
      const ownGoal = attack[team] === 1 ? 0 : Lp;
      const mine = players.filter((p) => p.team === team);
      const gk = mine.reduce<PlayerState | null>((best, p) => (!best || Math.abs(p.x - ownGoal) < Math.abs(best.x - ownGoal) ? p : best), null);
      if (gk && Math.abs(gk.x - ownGoal) < Math.min(16.5, Lp * 0.16)) gk.isGoalkeeper = true;
    }

    const ballState = this.ball
      ? { x: Math.min(Math.max(this.ball.x, 0), Lp), y: Math.min(Math.max(this.ball.y, 0), Wp), owner: null, confidence: Math.exp(-(t - this.ball.t)) }
      : null;
    const snapshot: PitchSnapshot | null = ballState && players.length
      ? { t, pitch: { length: Lp, width: Wp }, attack, ball: ballState, players, source: "live" }
      : null;
    const msg = camState === "lost"
      ? "Lost the camera (cut or replay?). Re-calibrate."
      : camState === "uncertain"
        ? "Camera unsure: positions on hold until the yellow lines lock on again. Re-calibrate if they stay off."
        : !ballState ? "Tracking players; looking for the ball…" : "Tracking.";
    return { snapshot, H, boxes, status: { phase: "tracking", camera: camState, lineFit, players: players.filter((p) => p.visible).length, message: msg } };
  }
}
