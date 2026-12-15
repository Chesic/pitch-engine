/**
 * Follows a moving camera (pan / zoom, e.g. Veo's follow-cam): keeps the
 * homography H that maps the current frame's pixels to pitch meters.
 *
 * Frame to frame it measures the camera's motion with optical flow, and several times a second
 * it re-locks onto the painted pitch lines so errors can't build up.
 * Feed it frames often (10+ per second): the smaller the motion between frames, the safer.
 */
import { apply, invert, mul, ransacHomography, ransacSimilarity, type Mat3, type Pt } from "./geometry.js";
import { goodFeatures, pyramid, toGray, trackPoints, type Gray } from "./flow.js";
import { coarseRelock, lineFit, linePixels, refineWithLines, type Box } from "./lines.js";
import { LineIndex } from "./pitchModel.js";
import type { RGBAImage } from "./teams.js";

export type CameraState = "ok" | "uncertain" | "lost";

export interface CameraUpdate {
  H: Mat3;
  state: CameraState;
  /** 0..1 how well the pitch lines line up (null if not checked this frame). */
  lineFit: number | null;
  tracked: number;
  /** Numbers for the debug log. */
  debug?: Record<string, number | string>;
}

const FLOW_WIDTH = 480;
const LEVELS = 4;

export class CameraTracker {
  private H: Mat3;
  /** Last frame the motion was measured from, its H and time. */
  private key: Gray[] | null = null;
  private keyH: Mat3;
  private keyT = 0;
  /** Camera motion in flow pixels per second (for the next frame's starting guess). */
  private vel: Pt = [0, 0];
  private index: LineIndex;
  private lastRefineT = -Infinity;
  private failSince: number | null = null;
  private lowFitSince: number | null = null;
  lastFit: number | null = null;

  constructor(H: Mat3, readonly length: number, readonly width: number) {
    this.H = H;
    this.keyH = H;
    this.index = new LineIndex(length, width);
  }

  get homography(): Mat3 {
    return this.H;
  }

  /** New calibration from the user: start over from this frame. */
  reset(H: Mat3, frame: RGBAImage, t = 0) {
    this.H = H;
    const { gray } = toGray(frame, FLOW_WIDTH);
    this.setKey(pyramid(gray, LEVELS), H, t);
    this.vel = [0, 0];
    this.failSince = null;
    this.lowFitSince = null;
    this.lastRefineT = -Infinity;
    this.lastFit = null;
  }

  private setKey(p: Gray[], H: Mat3, t: number) {
    this.key = p;
    this.keyH = H;
    this.keyT = t;
  }

  /** True for frame pixels that map inside the pitch (with a margin): where lines are trusted. */
  private insidePitch(margin: number) {
    const H = this.H;
    return (fx: number, fy: number) => {
      const [x, y] = apply(H, fx, fy);
      return x > -margin && x < this.length + margin && y > -margin && y < this.width + margin;
    };
  }

  update(frame: RGBAImage, t: number, players: Box[] = []): CameraUpdate {
    const { gray, scale } = toGray(frame, FLOW_WIDTH);
    const next = pyramid(gray, LEVELS);
    const debug: Record<string, number | string> = {};
    let tracked = 0;
    let flowOk = false;

    // 1. Camera motion since the key frame.
    if (this.key && this.key[0]!.width === gray.width && this.key[0]!.height === gray.height && t > this.keyT) {
      const s = scale;
      const span = t - this.keyT;
      const small = players.map((b) => ({ x: b.x * s, y: b.y * s, w: b.w * s, h: b.h * s }));
      const allow = (x: number, y: number) => !small.some((b) => x >= b.x - 3 && x <= b.x + b.w + 3 && y >= b.y - 3 && y <= b.y + b.h + 3);
      let pts = goodFeatures(this.key[0]!, 300, 8, allow);
      if (pts.length < 60) {
        // Smooth grass: top up with weaker corners (lines, ad boards, the crowd's edge).
        const more = goodFeatures(this.key[0]!, 300 - pts.length, 8, allow, 0.001);
        pts = pts.concat(more.filter((p) => pts.every((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) >= 8)));
      }
      const guess = (p: Pt): Pt => [p[0] + this.vel[0] * span, p[1] + this.vel[1] * span];
      const { from, to } = trackPoints(this.key, next, pts, 1.0, guess);
      let r = from.length >= 12 ? ransacHomography(from, to, 1.0, 200) : null;
      if (r) {
        // A full homography from points bunched in one band of the picture (often just the far
        // side) extrapolates badly to the rest. Then use the simpler pan/zoom/roll model instead
        // and let the line re-lock correct the perspective.
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        r.inliers.forEach((ok, i) => { if (ok) { const [x, y] = from[i]!; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); } });
        if (x1 - x0 < 0.6 * gray.width || y1 - y0 < 0.5 * gray.height) {
          const sim = ransacSimilarity(from, to, 1.0);
          if (sim) { r = sim; debug.model = "similarity"; }
        }
      }
      tracked = r?.inlierCount ?? 0;
      debug.corners = pts.length;
      debug.flowPoints = from.length;
      debug.inliers = tracked;
      if (r && r.inlierCount >= 12 && r.inlierCount >= 0.3 * from.length) {
        // M maps key-frame flow px -> current flow px. Convert to full-frame px.
        const S: Mat3 = [s, 0, 0, 0, s, 0, 0, 0, 1];
        const Mfull = mul(invert(S), mul(r.H, S));
        this.H = mul(this.keyH, invert(Mfull));
        // Camera speed in flow px/s, from the inliers' median displacement.
        const dx: number[] = [], dy: number[] = [];
        r.inliers.forEach((ok, i) => { if (ok) { dx.push(to[i]![0] - from[i]![0]); dy.push(to[i]![1] - from[i]![1]); } });
        const med = (v: number[]) => v.sort((a, b) => a - b)[v.length >> 1] ?? 0;
        this.vel = [med(dx) / span, med(dy) / span];
        debug.motionPx = Number(Math.hypot(med(dx), med(dy)).toFixed(1));
        this.setKey(next, this.H, t);
        flowOk = true;
        this.failSince = null;
      } else {
        // Keep measuring from the last good frame; meanwhile assume the camera keeps panning.
        this.failSince ??= t;
        if (t - this.failSince < 1.5) {
          const sx = (this.vel[0] * span) / s, sy = (this.vel[1] * span) / s;
          this.H = mul(this.keyH, invert([1, 0, sx, 0, 1, sy, 0, 0, 1]));
        } else {
          // Too long: the key frame is stale. Start again from here and rely on the lines.
          this.setKey(next, this.H, t);
          this.vel = [0, 0];
        }
      }
    } else if (!this.key) {
      this.setKey(next, this.H, t);
    }
    debug.flow = flowOk ? "ok" : "fail";

    // 2. Re-lock onto the painted lines (often: they're the only thing that can't drift).
    let fitOut: number | null = null;
    const unsure = !flowOk || (this.lastFit !== null && this.lastFit < 0.5);
    if (unsure || t - this.lastRefineT >= 0.05) {
      this.lastRefineT = t;
      const px = linePixels(frame, Math.max(2, Math.round(frame.width / 400)), players, this.insidePitch(unsure ? 8 : 4));
      debug.linePixels = px.length;
      if (px.length >= 30) {
        const fit0 = lineFit(this.H, px, this.index);
        debug.fitBefore = Number(fit0.toFixed(3));
        let accepted: Mat3 | null = null, fit = fit0;
        const plain = refineWithLines(this.H, px, this.index, frame.width, frame.height, 5);
        if (plain && plain.fit > 0.25 && plain.fit >= fit0 - 0.02) { accepted = plain.H; fit = plain.fit; }
        if (fit < 0.8) {
          // A good lock scores ~0.9. Below that we may be on the wrong spot: search wider.
          const c = coarseRelock(this.H, px, this.index, frame.width, frame.height);
          const wide = refineWithLines(c.H, px, this.index, frame.width, frame.height, 12);
          if (wide && wide.fit >= Math.max(0.6, fit + 0.05)) {
            accepted = wide.H; fit = wide.fit; debug.relock = 1;
          }
        }
        if (accepted) {
          this.H = accepted;
          this.setKey(next, accepted, t); // a line lock is a good place to measure motion from
        }
        fitOut = fit;
        this.lastFit = fit;
        this.lowFitSince = fit < 0.2 ? this.lowFitSince ?? t : null;
      }
    }

    // 3. How sure are we?
    let state: CameraState = "ok";
    if (!flowOk) state = "uncertain";
    if (this.lastFit !== null && this.lastFit < 0.35) state = "uncertain";
    if ((this.lowFitSince !== null && t - this.lowFitSince > 3) || (this.failSince !== null && t - this.failSince > 3 && (this.lastFit ?? 0) < 0.5)) state = "lost";
    if (fitOut !== null && fitOut >= 0.6) state = "ok"; // locked onto the lines: trust it
    return { H: this.H, state, lineFit: fitOut, tracked, debug };
  }
}
