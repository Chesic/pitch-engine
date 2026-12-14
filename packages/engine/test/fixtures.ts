import type { PitchSnapshot, PlayerState, TeamId } from "../src/index.js";

export const pl = (id: string, team: TeamId, x: number, y: number, extra: Partial<PlayerState> = {}): PlayerState => ({
  id, team, x, y, vx: 0, vy: 0, visible: true, confidence: 1, ...extra,
});

export const snapshot = (players: PlayerState[], ball: PitchSnapshot["ball"], t = 0): PitchSnapshot => ({
  t,
  pitch: { length: 105, width: 68 },
  attack: { A: 1, B: -1 },
  ball,
  players,
  source: "test",
});

/**
 * Team A (attacking right) on the ball near the edge of the box.
 * a9 is unmarked in front of goal; a7 on the wing is tightly marked.
 */
export function counterAttackScene(): PitchSnapshot {
  return snapshot(
    [
      pl("a1", "A", 8, 34, { isGoalkeeper: true }),
      pl("a4", "A", 55, 30),
      pl("a8", "A", 72, 34),
      pl("a7", "A", 80, 60),
      pl("a9", "A", 92, 36),
      pl("b1", "B", 103, 34, { isGoalkeeper: true }),
      pl("b2", "B", 81, 58),
      pl("b4", "B", 85, 18),
      pl("b5", "B", 74, 40),
      pl("b6", "B", 60, 25),
    ],
    { x: 73, y: 34, owner: "a8" },
  );
}

/**
 * Team A building up from the back under a press. A safe pass back to the
 * keeper competes with a risky pass through midfield; losing the ball here is
 * dangerous because it is close to A's own goal.
 */
export function buildUpScene(): PitchSnapshot {
  return snapshot(
    [
      pl("a1", "A", 4, 34, { isGoalkeeper: true }),
      pl("a5", "A", 18, 30),
      pl("a3", "A", 22, 8),
      pl("a6", "A", 34, 40),
      pl("a10", "A", 45, 22),
      pl("b9", "B", 24, 33),
      pl("b10", "B", 18, 20),
      pl("b8", "B", 31, 37),
      pl("b6", "B", 40, 24),
      pl("b7", "B", 26, 12),
      pl("b1", "B", 101, 34, { isGoalkeeper: true }),
    ],
    { x: 18, y: 30, owner: "a5" },
  );
}
