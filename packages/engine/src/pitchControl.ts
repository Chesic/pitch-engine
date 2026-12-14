import type { EngineParams } from "./params.js";
import type { PitchSnapshot, PlayerState, TeamId, Vec2 } from "./types.js";

const dist = (a: Vec2, b: Vec2) => Math.hypot(a.x - b.x, a.y - b.y);

/** Seconds for a player to reach `target`: they keep their current velocity during the reaction time, then run straight at top speed. */
export function timeToIntercept(p: PlayerState, target: Vec2, params: EngineParams): number {
  const rx = p.x + p.vx * params.reactionTime;
  const ry = p.y + p.vy * params.reactionTime;
  return params.reactionTime + Math.hypot(target.x - rx, target.y - ry) / params.maxPlayerSpeed;
}

/** Chance that a player with expected arrival `tti` has arrived by time T (logistic). */
export function probArrivedBy(T: number, tti: number, params: EngineParams): number {
  return 1 / (1 + Math.exp((-Math.PI / Math.sqrt(3) / params.ttiSigma) * (T - tti)));
}

export interface ControlResult {
  /** Probability the given team controls the ball at the target. */
  team: number;
  opponent: number;
  /** Seconds for the ball to arrive. */
  ballTime: number;
}

/**
 * Probability that `team` gains control of the ball if it is sent to `target`.
 * Players with lower confidence (estimated, off-screen) count for less.
 *
 * @param ballTimeOverride use this arrival time instead of pass travel time (e.g. for dribbles).
 */
export function pitchControlAt(
  target: Vec2,
  snap: PitchSnapshot,
  team: TeamId,
  params: EngineParams,
  ballTimeOverride?: number,
): ControlResult {
  const ballTime = ballTimeOverride ?? dist(snap.ball, target) / params.avgBallSpeed;

  const att: { tti: number; lambda: number }[] = [];
  const def: { tti: number; lambda: number }[] = [];
  for (const p of snap.players) {
    const isAtt = p.team === team;
    const kappa = isAtt ? 1 : p.isGoalkeeper ? params.kappaGK : params.kappaDef;
    const lambda = params.lambdaAtt * kappa * Math.max(0.1, p.confidence);
    (isAtt ? att : def).push({ tti: timeToIntercept(p, target, params), lambda });
  }
  if (att.length === 0) return { team: 0, opponent: 1, ballTime };
  if (def.length === 0) return { team: 1, opponent: 0, ballTime };

  const tauAtt = Math.min(...att.map((a) => a.tti));
  const tauDef = Math.min(...def.map((d) => d.tti));

  // Shortcut: one side is clearly first.
  if (tauAtt - Math.max(ballTime, tauDef) >= params.reactionTime * 4) return { team: 0, opponent: 1, ballTime };
  if (tauDef - Math.max(ballTime, tauAtt) >= params.reactionTime * 4) return { team: 1, opponent: 0, ballTime };

  // Only players who could realistically get there matter (the "lighten the load" step).
  const window = params.reactionTime * 4;
  const attN = att.filter((a) => a.tti - tauAtt < window);
  const defN = def.filter((d) => d.tti - tauDef < window);

  const pa = new Float64Array(attN.length);
  const pd = new Float64Array(defN.length);
  let totA = 0;
  let totD = 0;
  const dt = params.integrationDt;
  for (let T = ballTime; T < ballTime + params.maxIntegrationTime; T += dt) {
    const remaining = 1 - totA - totD;
    if (remaining < params.convergenceTol) break;
    let sumA = 0;
    let sumD = 0;
    for (let i = 0; i < attN.length; i++) {
      const a = attN[i]!;
      pa[i]! += Math.max(0, remaining * probArrivedBy(T, a.tti, params) * a.lambda) * dt;
      sumA += pa[i]!;
    }
    for (let i = 0; i < defN.length; i++) {
      const d = defN[i]!;
      pd[i]! += Math.max(0, remaining * probArrivedBy(T, d.tti, params) * d.lambda) * dt;
      sumD += pd[i]!;
    }
    totA = sumA;
    totD = sumD;
  }
  const total = totA + totD || 1;
  return { team: totA / total, opponent: totD / total, ballTime };
}

export interface ControlGrid {
  cols: number;
  rows: number;
  cellSize: number;
  /** Row-major: values[row * cols + col] = control for `team` at the cell center. */
  values: Float32Array;
}

/** Pitch control surface for drawing heatmaps. */
export function pitchControlGrid(snap: PitchSnapshot, team: TeamId, params: EngineParams, cellSize = 2): ControlGrid {
  const cols = Math.ceil(snap.pitch.length / cellSize);
  const rows = Math.ceil(snap.pitch.width / cellSize);
  const values = new Float32Array(cols * rows);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const target = { x: (c + 0.5) * cellSize, y: (r + 0.5) * cellSize };
      values[r * cols + c] = pitchControlAt(target, snap, team, params).team;
    }
  }
  return { cols, rows, cellSize, values };
}
