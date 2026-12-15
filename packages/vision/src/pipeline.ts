/**
 * Live pipeline in one place: video frame in, PitchSnapshot out. Used by the probes and tests;
 * the board runs the same parts split up (camera worker, detect worker, LiveTracker on the page).
 * calibrate() once with clicked landmarks, then process() each frame.
 */
import { CameraTracker } from "./camera.js";
import type { Detector } from "./detect.js";
import { BlobDetector } from "./detect.js";
import { apply, fitHomography, invert, type Mat3, type Pt } from "./geometry.js";
import { estimateGrass, LiveTracker, type ColoredDetection, type FrameResult } from "./liveTracker.js";
import { shirtColor, type Lab, type RGBAImage } from "./teams.js";

export type { FrameBox, FrameResult } from "./liveTracker.js";

export interface PipelineOptions {
  length: number;
  width: number;
  teamAColor?: string | null;
  perTeam?: number;
}

export class LivePipeline {
  private camera: CameraTracker | null = null;
  private grass: Lab = [50, -40, 30];
  readonly tracker: LiveTracker;

  constructor(private detector: Detector, private opts: PipelineOptions) {
    if (detector instanceof BlobDetector) detector.setGrass(this.grass);
    this.tracker = new LiveTracker(opts);
  }

  get length() { return this.opts.length; }
  get width() { return this.opts.width; }
  get calibrated() { return this.camera !== null; }

  setDetector(d: Detector) {
    this.detector = d;
    if (d instanceof BlobDetector) d.setGrass(this.grass);
  }

  setAttack(dirA: 1 | -1 | null) { this.tracker.setAttack(dirA); }
  setTeamAColor(hex: string | null) { this.tracker.setTeamAColor(hex); }
  relearnTeams() { this.tracker.relearnTeams(); }

  /** Clicked image points and the pitch landmarks they are. 4+ needed. */
  calibrate(imagePts: Pt[], pitchPts: Pt[], frame: RGBAImage, t = 0): { error: number; H: Mat3 } {
    const H = fitHomography(imagePts, pitchPts);
    let err = 0;
    imagePts.forEach((p, i) => {
      const q = apply(H, p[0], p[1]);
      err = Math.max(err, Math.hypot(q[0] - pitchPts[i]![0], q[1] - pitchPts[i]![1]));
    });
    this.camera ??= new CameraTracker(H, this.opts.length, this.opts.width);
    this.camera.reset(H, frame, t);
    this.grass = estimateGrass(frame, H, this.opts.length, this.opts.width, this.grass);
    if (this.detector instanceof BlobDetector) this.detector.setGrass(this.grass);
    this.tracker.resetTracks();
    return { error: err, H };
  }

  /** Follow the camera only (for frames between detections). */
  trackCamera(frame: RGBAImage, t: number) {
    return this.camera?.update(frame, t) ?? null;
  }

  async process(frame: RGBAImage, t: number, opts: { camera?: boolean } = {}): Promise<FrameResult> {
    if (!this.camera) {
      return { snapshot: null, H: null, boxes: [], status: { phase: "needs-calibration", camera: "lost", lineFit: null, players: 0, message: "Click pitch landmarks to calibrate." } };
    }
    const { length: Lp, width: Wp } = this.opts;
    const prevH = this.camera.homography;
    const dets = await this.detector.detect(frame, (x, y) => {
      const [px, py] = apply(prevH, x, y);
      return px > -2 && px < Lp + 2 && py > -2 && py < Wp + 2;
    });
    const persons = dets.filter((d) => d.cls === "person");
    const cam = opts.camera === false
      ? { H: prevH, state: this.lastState, lineFit: this.camera.lastFit }
      : this.camera.update(frame, t, persons);
    this.lastState = cam.state;
    const colored: ColoredDetection[] = dets.map((d) => ({ ...d, color: d.cls === "person" ? shirtColor(frame, d, this.grass) : null }));
    return this.tracker.update(colored, cam.H, t, cam.state, cam.lineFit ?? this.camera.lastFit);
  }
  private lastState: "ok" | "uncertain" | "lost" = "ok";

  /** Pitch -> image mapping for drawing (inverse of H). */
  static imageMapping(H: Mat3): Mat3 {
    return invert(H);
  }
}
