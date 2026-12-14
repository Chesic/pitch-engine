/**
 * PitchSnapshot: the engine's only input, like a FEN string for a chess engine.
 * Any source (open dataset, broadcast vision, own camera) that can fill this in
 * can be analyzed. No team names, rosters or match history are needed.
 *
 * Coordinates are meters. Origin is a corner of the pitch:
 * x runs along the length [0, pitch.length], y across the width [0, pitch.width].
 */

export type TeamId = "A" | "B";

export interface Vec2 {
  x: number;
  y: number;
}

export interface PlayerState {
  /** Stable ID within one match/stream, e.g. a tracker ID. */
  id: string;
  team: TeamId;
  x: number;
  y: number;
  /** Velocity in m/s. Use 0 if unknown. */
  vx: number;
  vy: number;
  /** True if seen in this frame; false if estimated (off-screen). */
  visible: boolean;
  /** 0..1. How sure the input adapter is about this position. */
  confidence: number;
  isGoalkeeper?: boolean;
}

export interface BallState {
  x: number;
  y: number;
  z?: number;
  /** Player ID in possession, if known. */
  owner?: string | null;
  /** 0..1. How sure the input adapter is about the ball position. */
  confidence?: number;
}

export interface PitchSnapshot {
  /** Seconds since the start of the match or stream. */
  t: number;
  pitch: { length: number; width: number };
  /** Direction each team attacks in: +1 = towards x = length, -1 = towards x = 0. */
  attack: Record<TeamId, 1 | -1>;
  ball: BallState;
  players: PlayerState[];
  /** Free-form tag for the adapter that produced this snapshot. */
  source?: string;
}

export const otherTeam = (t: TeamId): TeamId => (t === "A" ? "B" : "A");
