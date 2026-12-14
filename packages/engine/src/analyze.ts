import { findActivePlayers, type ActivePlayer } from "./activePlayers.js";
import { generateOptions, scoreOption, type ScoredOption } from "./options.js";
import { withParams, type EngineParams } from "./params.js";
import { pitchControlAt } from "./pitchControl.js";
import type { PitchSnapshot, PlayerState, TeamId } from "./types.js";
import { otherTeam } from "./types.js";
import { positionValue } from "./value.js";

export interface AnalyzeOptions {
  /** 0 = protect a lead, 0.5 = balanced, 1 = need a goal. */
  riskAppetite?: number;
  /** How many ranked options to return. */
  topN?: number;
  params?: Partial<EngineParams>;
}

export interface Analysis {
  t: number;
  carrier: PlayerState | null;
  possessingTeam: TeamId | null;
  /** Possessing team's control of the ball right now. */
  ballControl: number;
  active: ActivePlayer[];
  /** Best options for the carrier, best first. */
  options: ScoredOption[];
  /** Per-team threat at this instant: feed this to MomentumTracker. */
  threat: Record<TeamId, number>;
  /** Average confidence of the active players. */
  confidence: number;
}

function findCarrier(snap: PitchSnapshot, radius: number): PlayerState | null {
  if (snap.ball.owner) return snap.players.find((p) => p.id === snap.ball.owner) ?? null;
  let best: PlayerState | null = null;
  let bestD = radius;
  for (const p of snap.players) {
    const d = Math.hypot(p.x - snap.ball.x, p.y - snap.ball.y);
    if (d < bestD) {
      bestD = d;
      best = p;
    }
  }
  return best;
}

/** Analyze one position. Pure function: same snapshot in, same answer out. */
export function analyze(snap: PitchSnapshot, opts: AnalyzeOptions = {}): Analysis {
  const params = withParams(opts.params);
  const appetite = opts.riskAppetite ?? 0.5;
  const carrier = findCarrier(snap, params.carrierRadius);

  let possessingTeam: TeamId | null = carrier?.team ?? null;
  let ballControl: number;
  if (possessingTeam) {
    ballControl = pitchControlAt(snap.ball, snap, possessingTeam, params, 0).team;
  } else {
    // Loose ball: whoever is more likely to win it.
    const cA = pitchControlAt(snap.ball, snap, "A", params, 0).team;
    possessingTeam = cA >= 0.5 ? "A" : "B";
    ballControl = Math.max(cA, 1 - cA);
  }

  const active = findActivePlayers(snap, carrier ? possessingTeam : null, params);
  const options = carrier
    ? generateOptions(snap, carrier, active, params)
        .map((o) => scoreOption(o, snap, carrier, appetite, params))
        .sort((a, b) => b.score - a.score)
        .slice(0, opts.topN ?? 3)
    : [];

  // Threat: control * best of "value where we are" and "value of the best option".
  const here = positionValue(snap.ball, possessingTeam, snap);
  const bestOpt = options[0] ? Math.max(0, options[0].pSuccess * options[0].valueIfSuccess) : 0;
  const opp = otherTeam(possessingTeam);
  const threat = { A: 0, B: 0 } as Record<TeamId, number>;
  threat[possessingTeam] = ballControl * Math.max(here, bestOpt);
  threat[opp] = (1 - ballControl) * positionValue(snap.ball, opp, snap);

  const conf = active.length
    ? active.reduce((s, a) => s + (snap.players.find((p) => p.id === a.id)?.confidence ?? 0), 0) / active.length
    : 0;

  return { t: snap.t, carrier, possessingTeam, ballControl, active, options, threat, confidence: conf };
}
