import type { EngineParams } from "./params.js";
import { timeToIntercept } from "./pitchControl.js";
import type { PitchSnapshot, PlayerState, TeamId } from "./types.js";

export type ActiveReason = "near_ball" | "pass_target" | "marking";

export interface ActivePlayer {
  id: string;
  team: TeamId;
  timeToBall: number;
  reason: ActiveReason;
}

/**
 * Picks the players who matter for the current moment so the engine only runs
 * full calculations on them:
 * - near_ball: can reach the ball within `activeTimeThreshold` seconds.
 * - pass_target: teammate of the team in possession, within pass range.
 * - marking: opponent who could reach a pass target within `activeTimeThreshold`.
 */
export function findActivePlayers(
  snap: PitchSnapshot,
  possessingTeam: TeamId | null,
  params: EngineParams,
): ActivePlayer[] {
  const result = new Map<string, ActivePlayer>();
  const ttb = new Map<string, number>();
  for (const p of snap.players) ttb.set(p.id, timeToIntercept(p, snap.ball, params));

  for (const p of snap.players) {
    const t = ttb.get(p.id)!;
    if (t <= params.activeTimeThreshold) result.set(p.id, { id: p.id, team: p.team, timeToBall: t, reason: "near_ball" });
  }

  if (possessingTeam) {
    const targets: PlayerState[] = [];
    for (const p of snap.players) {
      if (p.team !== possessingTeam || p.id === snap.ball.owner) continue;
      if (Math.hypot(p.x - snap.ball.x, p.y - snap.ball.y) <= params.maxPassDistance) {
        targets.push(p);
        if (!result.has(p.id)) result.set(p.id, { id: p.id, team: p.team, timeToBall: ttb.get(p.id)!, reason: "pass_target" });
      }
    }
    for (const d of snap.players) {
      if (d.team === possessingTeam || result.has(d.id)) continue;
      if (targets.some((t) => timeToIntercept(d, t, params) <= params.activeTimeThreshold)) {
        result.set(d.id, { id: d.id, team: d.team, timeToBall: ttb.get(d.id)!, reason: "marking" });
      }
    }
  }
  return [...result.values()].sort((a, b) => a.timeToBall - b.timeToBall);
}
