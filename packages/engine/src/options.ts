import type { ActivePlayer } from "./activePlayers.js";
import type { EngineParams } from "./params.js";
import { pitchControlAt, probArrivedBy, timeToIntercept } from "./pitchControl.js";
import type { PitchSnapshot, PlayerState, Vec2 } from "./types.js";
import { otherTeam } from "./types.js";
import { goalFor, positionValue, shotXg } from "./value.js";

export type OptionKind = "pass" | "pass_space" | "carry" | "shot";

export interface Option {
  kind: OptionKind;
  target: Vec2;
  receiverId?: string;
}

export interface ScoredOption extends Option {
  /** Chance the action works. */
  pSuccess: number;
  /** Value of the position if it works (for a shot: 1 = goal). */
  valueIfSuccess: number;
  /** Opponent's value at the spot where the ball would be lost. */
  counterDanger: number;
  /** (1 - pSuccess) * counterDanger: expected counterattack threat. */
  risk: number;
  /** pSuccess * valueIfSuccess - risk: neutral expected value. */
  expectedValue: number;
  /** pSuccess * valueIfSuccess - lambda * risk: what the ranking uses. */
  score: number;
}

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const inPitch = (p: Vec2, s: PitchSnapshot): Vec2 => ({
  x: clamp(p.x, 0.5, s.pitch.length - 0.5),
  y: clamp(p.y, 0.5, s.pitch.width - 0.5),
});

/** Candidate actions for the ball carrier. Passes go only to active pass targets. */
export function generateOptions(
  snap: PitchSnapshot,
  carrier: PlayerState,
  active: ActivePlayer[],
  params: EngineParams,
): Option[] {
  const opts: Option[] = [];
  const ball = snap.ball;

  for (const a of active) {
    if (a.team !== carrier.team || a.id === carrier.id) continue;
    const r = snap.players.find((p) => p.id === a.id)!;
    // Lead the receiver by where they will be when the ball arrives.
    const t = Math.hypot(r.x - ball.x, r.y - ball.y) / params.avgBallSpeed;
    opts.push({ kind: "pass", receiverId: r.id, target: inPitch({ x: r.x + r.vx * t, y: r.y + r.vy * t }, snap) });
  }

  const dir = snap.attack[carrier.team];
  for (const d of [12, 22, 32]) {
    for (const deg of [-60, -30, 0, 30, 60]) {
      const rad = (deg * Math.PI) / 180;
      opts.push({ kind: "pass_space", target: inPitch({ x: ball.x + dir * d * Math.cos(rad), y: ball.y + d * Math.sin(rad) }, snap) });
    }
  }

  for (let k = 0; k < 8; k++) {
    const rad = (k * Math.PI) / 4;
    opts.push({ kind: "carry", target: inPitch({ x: ball.x + 6 * Math.cos(rad), y: ball.y + 6 * Math.sin(rad) }, snap) });
  }

  const goal = goalFor(carrier.team, snap);
  if (Math.hypot(goal.x - ball.x, goal.y - ball.y) <= params.maxShotDistance) opts.push({ kind: "shot", target: goal });

  return opts;
}

/** Chance the pass is not cut out on its way: each defender's best interception chance along the path. */
function pathSafety(from: Vec2, to: Vec2, snap: PitchSnapshot, carrier: PlayerState, params: EngineParams): number {
  const len = Math.hypot(to.x - from.x, to.y - from.y);
  let safety = 1;
  for (const d of snap.players) {
    if (d.team === carrier.team) continue;
    let worst = 0;
    for (let k = 1; k <= 6; k++) {
      const f = k / 7; // stop short of the target; the target itself is handled by pitch control
      const pt = { x: from.x + (to.x - from.x) * f, y: from.y + (to.y - from.y) * f };
      const ballT = (len * f) / params.avgBallSpeed;
      worst = Math.max(worst, probArrivedBy(ballT, timeToIntercept(d, pt, params), params));
    }
    safety *= 1 - worst * Math.max(0.1, d.confidence);
  }
  return safety;
}

/**
 * Risk appetite 0..1 maps to lambda, the weight on counterattack risk:
 * 0 = protect a lead (lambda 4), 0.5 = balanced (1, plain expected value),
 * 1 = need a goal (0: only the upside counts).
 */
export function riskLambda(appetite: number): number {
  const a = clamp(appetite, 0, 1);
  return a <= 0.5 ? 4 - 6 * a : 2 * (1 - a);
}

export function scoreOption(
  opt: Option,
  snap: PitchSnapshot,
  carrier: PlayerState,
  riskAppetite: number,
  params: EngineParams,
): ScoredOption {
  const team = carrier.team;
  const opp = otherTeam(team);
  const ball = snap.ball;
  let pSuccess: number;
  let valueIfSuccess: number;
  let lossAt: Vec2;

  if (opt.kind === "shot") {
    pSuccess = shotXg(ball, team, snap);
    valueIfSuccess = 1;
    lossAt = { x: opt.target.x, y: opt.target.y }; // rebound or goal kick, deep in the opponent's half
  } else if (opt.kind === "carry") {
    const len = Math.hypot(opt.target.x - ball.x, opt.target.y - ball.y);
    pSuccess = pitchControlAt(opt.target, snap, team, params, len / params.carrySpeed).team;
    valueIfSuccess = positionValue(opt.target, team, snap);
    lossAt = opt.target;
  } else {
    pSuccess = pathSafety(ball, opt.target, snap, carrier, params) * pitchControlAt(opt.target, snap, team, params).team;
    valueIfSuccess = positionValue(opt.target, team, snap);
    lossAt = { x: (ball.x + opt.target.x) / 2, y: (ball.y + opt.target.y) / 2 };
  }

  const counterDanger = positionValue(lossAt, opp, snap);
  const risk = (1 - pSuccess) * counterDanger;
  const gain = pSuccess * valueIfSuccess;
  return {
    ...opt,
    pSuccess,
    valueIfSuccess,
    counterDanger,
    risk,
    expectedValue: gain - risk,
    score: gain - riskLambda(riskAppetite) * risk,
  };
}
