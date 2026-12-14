import type { PitchSnapshot, TeamId, Vec2 } from "./types.js";

export const GOAL_WIDTH = 7.32;

/** The goal that `team` is attacking. */
export function goalFor(team: TeamId, snap: PitchSnapshot): Vec2 {
  return { x: snap.attack[team] === 1 ? snap.pitch.length : 0, y: snap.pitch.width / 2 };
}

/** Angle (radians) the goal mouth covers when seen from `p`. Bigger = better shooting position. */
export function goalAngle(p: Vec2, goal: Vec2): number {
  const ax = goal.x - p.x;
  const ay = goal.y - GOAL_WIDTH / 2 - p.y;
  const bx = goal.x - p.x;
  const by = goal.y + GOAL_WIDTH / 2 - p.y;
  const cross = ax * by - ay * bx;
  const dot = ax * bx + ay * by;
  return Math.abs(Math.atan2(cross, dot));
}

/**
 * Heuristic value of `team` having the ball at `p`: roughly the chance this
 * possession ends in a goal. Shaped as a power law of goal angle and calibrated
 * by hand: ~0.2 at the penalty spot, ~0.05 at 25 m, ~0.015 at halfway.
 *
 * PLACEHOLDER: research/ should replace this with an expected-threat (xT/EPV)
 * grid fitted on data whose license allows commercial use. Keep the same signature.
 */
export function positionValue(p: Vec2, team: TeamId, snap: PitchSnapshot): number {
  const theta = goalAngle(p, goalFor(team, snap));
  return Math.min(0.5, 0.002 + 0.44 * Math.pow(theta, 1.76));
}

const sign = (a: Vec2, b: Vec2, c: Vec2) => (a.x - c.x) * (b.y - c.y) - (b.x - c.x) * (a.y - c.y);
function inTriangle(p: Vec2, a: Vec2, b: Vec2, c: Vec2): boolean {
  const d1 = sign(p, a, b);
  const d2 = sign(p, b, c);
  const d3 = sign(p, c, a);
  const neg = d1 < 0 || d2 < 0 || d3 < 0;
  const pos = d1 > 0 || d2 > 0 || d3 > 0;
  return !(neg && pos);
}

/**
 * Heuristic expected goals for a shot from `from`. Each opponent standing in
 * the shooting triangle (ball to both posts) cuts the chance; the keeper less so
 * because they are already priced into the base value.
 */
export function shotXg(from: Vec2, team: TeamId, snap: PitchSnapshot): number {
  const goal = goalFor(team, snap);
  const postL = { x: goal.x, y: goal.y - GOAL_WIDTH / 2 };
  const postR = { x: goal.x, y: goal.y + GOAL_WIDTH / 2 };
  let xg = positionValue(from, team, snap);
  for (const p of snap.players) {
    if (p.team === team) continue;
    if (inTriangle(p, from, postL, postR)) xg *= p.isGoalkeeper ? 0.9 : 0.65;
  }
  return xg;
}
