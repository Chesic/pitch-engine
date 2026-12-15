/**
 * Follows a moving camera (pan / zoom, e.g. Veo's follow-cam): keeps the
 * homography H that maps the current frame's pixels to pitch meters.
 */
import { apply, invert, mul, ransacHomography, type Mat3, type Pt } from "./geometry.js";
import { goodFeatures, pyramid, toGray, trackPoints, type Gray } from "./flow.js";
import { linePixels, refineWithLines, type Box } from "./lines.js";
import { lineModel } from "./pitchModel.js";
import type { RGBAImage } from "./teams.js";

export type CameraState = "ok" | "uncertain" | "lost";

export interface CameraUpdate {
  H: Mat3;
  state: CameraState;
  /** 0..1 how well the pitch lines line up (null if not checked this frame). */
  lineFit: number | null;
  tracked: number;
}

const FLOW_WIDTH = 480;

export class CameraTracker {
  private H: Mat3;
  private prev: Gray[] | null = null;
  private scale = 1;
  private lines: Pt[][];
  private lastRefineT = -Infinity;
  private badFrames = 0;
  lastFit: number | null = null;

  constructor(H: Mat3, readonly length: number, readonly width: number) {
    this.H = H;
    this.lines = lineModel(length, width);
  }

  get homography(): Mat3 {
    return this.H;
  }

  /** New calibration from the user: start over from this frame. */
  reset(H: Mat3, frame: RGBAImage) {
    this.H = H;
    const { gray, scale } = toGray(frame, FLOW_WIDTH);
    this.prev = pyramid(gray, 3);
    this.scale = scale;
    this.badFrames = 0;
    this.lastRefineT = -Infinity;
  }

  /** True for frame pixels that map inside the pitch (with a margin): where lines are trusted. */
  private insidePitch(margin = 4) {
    const H = this.H;
    return (fx: number, fy: number) => {
      const [x, y] = apply(H, fx, fy);
      return x > -margin && x < this.length + margin && y > -margin && y < this.width + margin;
    };
  }

  update(frame: RGBAImage, t: number, players: Box[] = []): CameraUpdate {
    const { gray, scale } = toGray(frame, FLOW_WIDTH);
    const next = pyramid(gray, 3);
    let state: CameraState = "ok";
    let tracked = 0;
    if (this.prev && this.prev[0]!.width === gray.width && this.prev[0]!.height === gray.height) {
      const s = this.scale;
      const small = players.map((b) => ({ x: b.x * s, y: b.y * s, w: b.w * s, h: b.h * s }));
      const pts = goodFeatures(this.prev[0]!, 300, 8, (x, y) => !small.some((b) => x >= b.x - 3 && x <= b.x + b.w + 3 && y >= b.y - 3 && y <= b.y + b.h + 3));
      const { from, to } = trackPoints(this.prev, next, pts);
      const r = from.length >= 12 ? ransacHomography(from, to, 1.0, 200) : null;
      tracked = r?.inlierCount ?? 0;
      if (r && r.inlierCount >= 12 && r.inlierCount >= 0.4 * from.length) {
        // M maps previous small-frame px -> current small-frame px. Convert to full-frame px.
        const S: Mat3 = [s, 0, 0, 0, s, 0, 0, 0, 1];
        const Mfull = mul(invert(S), mul(r.H, S));
        this.H = mul(this.H, invert(Mfull));
        this.badFrames = 0;
      } else {
        this.badFrames++;
        state = this.badFrames > 3 ? "lost" : "uncertain";
      }
    }
    this.prev = next;
    this.scale = scale;

    let lineFit: number | null = null;
    if (state !== "lost" && t - this.lastRefineT >= 0.5) {
      this.lastRefineT = t;
      const inside = this.insidePitch();
      const px = linePixels(frame, Math.max(2, Math.round(frame.width / 400)), players, inside);
      const res = refineWithLines(this.H, px, this.lines, frame.width, frame.height, { length: this.length, width: this.width });
      if (res && res.fit > 0.25) {
        this.H = res.H;
        lineFit = res.fit;
      } else if (px.length >= 30) {
        lineFit = res?.fit ?? 0;
      }
      this.lastFit = lineFit;
      if (lineFit !== null && lineFit < 0.15 && state === "ok") state = "uncertain";
    }
    return { H: this.H, state, lineFit, tracked };
  }
}
