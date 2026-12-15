/**
 * Live pipeline: video frame in, PitchSnapshot out.
 * calibrate() once with clicked landmarks, then process() each frame.
 */
import type { PitchSnapshot, PlayerState, TeamId } from "@pitch-engine/engine";
import { CameraTracker, type CameraState } from "./camera.js";
import type { Detection, Detector } from "./detect.js";
import { BlobDetector } from "./detect.js";
import { apply, fitHomography, invert, type Mat3, type Pt } from "./geometry.js";
import { rgbToLab, shirtColor, TeamClassifier, type Lab, type RGBAImage } from "./teams.js";
import { TeamTracker } from "./track.js";

export interface PipelineOptions {
  length: number;
  width: number;
  teamAColor?: string | null;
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

const LEARN_SAMPLES = 60;
const LEARN_SECONDS = 3;

export class LivePipeline {
  private camera: CameraTracker | null = null;
  private grass: Lab = [50, -40, 30];
  private samples: Lab[] = [];
  private learnStart: number | null = null;
  private teams: TeamClassifier | null = null;
  private trackers = { A: new TeamTracker("A"), B: new TeamTracker("B") };
  private ball: { x: number; y: number; t: number } | null = null;
  private meanX = { A: 0, B: 0, n: 0 };
  private attackOverride: 1 | -1 | null = null;

  constructor(private detector: Detector, private opts: PipelineOptions) {
    if (detector instanceof BlobDetector) detector.setGrass(this.grass);
  }

  get length() {
    return this.opts.length;
  }
  get width() {
    return this.opts.width;
  }

  get calibrated() {
    return this.camera !== null;
  }

  setDetector(d: Detector) {
    this.detector = d;
    if (d instanceof BlobDetector) d.setGrass(this.grass);
  }

  /** Team A's attacking direction: +1 to the right, -1 left, null = work it out. */
  setAttack(dirA: 1 | -1 | null) {
    this.attackOverride = dirA;
  }

  setTeamAColor(hex: string | null) {
    this.opts.teamAColor = hex;
    if (this.samples.length >= 10) this.teams = new TeamClassifier(this.samples, hex);
  }

  /** Clicked image points and the pitch landmarks they are. 4+ needed. */
  calibrate(imagePts: Pt[], pitchPts: Pt[], frame: RGBAImage): { error: number; H: Mat3 } {
    const H = fitHomography(imagePts, pitchPts);
    let err = 0;
    imagePts.forEach((p, i) => {
      const q = apply(H, p[0], p[1]);
      err = Math.max(err, Math.hypot(q[0] - pitchPts[i]![0], q[1] - pitchPts[i]![1]));
    });
    this.camera ??= new CameraTracker(H, this.opts.length, this.opts.width);
    this.camera.reset(H, frame);
    this.grass = this.estimateGrass(frame, H);
    if (this.detector instanceof BlobDetector) this.detector.setGrass(this.grass);
    this.trackers.A.reset();
    this.trackers.B.reset();
    return { error: err, H };
  }

  /** Forget the team colors (e.g. if they were learned from a bad stretch). */
  relearnTeams() {
    this.teams = null;
    this.samples = [];
    this.learnStart = null;
  }

  private estimateGrass(frame: RGBAImage, H: Mat3): Lab {
    const L: number[] = [], A: number[] = [], B: number[] = [];
    const step = Math.max(4, Math.round(frame.width / 120));
    for (let y = 0; y < frame.height; y += step)
      for (let x = 0; x < frame.width; x += step) {
        const [px, py] = apply(H, x, y);
        if (!(px > 1 && px < this.opts.length - 1 && py > 1 && py < this.opts.width - 1)) continue;
        const i = (y * frame.width + x) * 4;
        const lab = rgbToLab(frame.data[i]!, frame.data[i + 1]!, frame.data[i + 2]!);
        L.push(lab[0]); A.push(lab[1]); B.push(lab[2]);
      }
    if (L.length < 10) return this.grass;
    const med = (v: number[]) => v.sort((a, b) => a - b)[v.length >> 1]!;
    return [med(L), med(A), med(B)];
  }

  async process(frame: RGBAImage, t: number): Promise<FrameResult> {
    if (!this.camera) {
      return { snapshot: null, H: null, boxes: [], status: { phase: "needs-calibration", camera: "lost", lineFit: null, players: 0, message: "Click pitch landmarks to calibrate." } };
    }
    const { length: Lp, width: Wp } = this.opts;
    const insideImg = (H: Mat3, margin: number) => (x: number, y: number) => {
      const [px, py] = apply(H, x, y);
      return px > -margin && px < Lp + margin && py > -margin && py < Wp + margin;
    };

    // Detect first (on the previous calibration) so player boxes can be ignored when following the camera.
    const prevH = this.camera.homography;
    const dets = await this.detector.detect(frame, insideImg(prevH, 2));
    const persons = dets.filter((d) => d.cls === "person");
    const cam = this.camera.update(frame, t, persons);
    const H = cam.H;
    const inside = insideImg(H, 3);

    const boxes: FrameBox[] = [];
    const learning = !this.teams;
    if (learning && this.learnStart === null) this.learnStart = t;
    const byTeam: Record<TeamId, { x: number; y: number; team: TeamId; score: number }[]> = { A: [], B: [] };
    for (const d of persons) {
      const fx = d.x + d.w / 2, fy = d.y + d.h;
      if (!inside(fx, fy)) continue;
      const color = shirtColor(frame, d, this.grass);
      if (learning) {
        if (color) this.samples.push(color);
        boxes.push({ ...d, team: null });
        continue;
      }
      const team = this.teams!.classify(color);
      boxes.push({ ...d, team });
      if (!team) continue;
      const [px, py] = apply(H, fx, fy);
      byTeam[team].push({ x: px, y: py, team, score: d.score });
    }
    for (const b of dets.filter((d) => d.cls === "ball")) boxes.push({ ...b, team: null });

    if (learning) {
      if (this.samples.length >= LEARN_SAMPLES && t - this.learnStart! >= LEARN_SECONDS) {
        this.teams = new TeamClassifier(this.samples, this.opts.teamAColor);
      }
      return {
        snapshot: null, H, boxes,
        status: { phase: "learning-teams", camera: cam.state, lineFit: cam.lineFit, players: persons.length, message: `Learning team colors… (${this.samples.length}/${LEARN_SAMPLES})` },
      };
    }

    const lost = cam.state === "lost";
    if (!lost) {
      this.trackers.A.update(byTeam.A, t);
      this.trackers.B.update(byTeam.B, t);
      for (const team of ["A", "B"] as const) {
        if (!byTeam[team].length) continue;
        const m = byTeam[team].reduce((s, p) => s + p.x, 0) / byTeam[team].length;
        this.meanX[team] += m;
      }
      this.meanX.n++;
    }

    // Ball: the detection nearest the last ball position, mapped to the pitch.
    const balls = dets.filter((d) => d.cls === "ball").map((d) => {
      const [x, y] = apply(H, d.x + d.w / 2, d.y + d.h);
      return { x, y, score: d.score };
    }).filter((b) => b.x > -2 && b.x < Lp + 2 && b.y > -2 && b.y < Wp + 2);
    if (balls.length) {
      const prev = this.ball;
      balls.sort((a, b) => (prev ? Math.hypot(a.x - prev.x, a.y - prev.y) - Math.hypot(b.x - prev.x, b.y - prev.y) : b.score - a.score));
      this.ball = { x: balls[0]!.x, y: balls[0]!.y, t };
    }

    let players: PlayerState[] = [...this.trackers.A.players(t, Lp, Wp), ...this.trackers.B.players(t, Lp, Wp)];
    if (lost || cam.state === "uncertain") players = players.map((p) => ({ ...p, confidence: p.confidence * 0.5 }));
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
    const msg = lost
      ? "Lost the camera (cut or replay?). Re-calibrate."
      : cam.state === "uncertain"
        ? "Camera tracking unsure: check the overlay lines; re-calibrate if they're off."
        : !ballState ? "Tracking players; looking for the ball…" : "Tracking.";
    return { snapshot, H, boxes, status: { phase: "tracking", camera: cam.state, lineFit: cam.lineFit ?? this.camera.lastFit, players: players.filter((p) => p.visible).length, message: msg } };
  }

  /** Pitch -> image mapping for drawing (inverse of H). */
  static imageMapping(H: Mat3): Mat3 {
    return invert(H);
  }
}
