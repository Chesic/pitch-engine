import type { TeamId } from "./types.js";

export interface MomentumPoint {
  t: number;
  /** Smoothed threat per team. */
  A: number;
  B: number;
  /** A - B: positive means team A has momentum. Plot this as the line graph. */
  net: number;
  /** 0..1: low when many positions were estimated. Draw as a band around the line. */
  confidence: number;
}

/**
 * Turns per-snapshot threat into a smooth momentum line using an exponential
 * moving average with time constant `window` seconds. Works with any frame rate.
 */
export class MomentumTracker {
  private a = 0;
  private b = 0;
  private lastT: number | null = null;
  readonly series: MomentumPoint[] = [];

  constructor(private readonly window = 10) {}

  push(t: number, threat: Record<TeamId, number>, confidence: number): MomentumPoint {
    if (this.lastT === null) {
      this.a = threat.A;
      this.b = threat.B;
    } else {
      const dt = Math.max(0, t - this.lastT);
      const alpha = 1 - Math.exp(-dt / this.window);
      this.a += alpha * (threat.A - this.a);
      this.b += alpha * (threat.B - this.b);
    }
    this.lastT = t;
    const pt = { t, A: this.a, B: this.b, net: this.a - this.b, confidence };
    this.series.push(pt);
    return pt;
  }
}
