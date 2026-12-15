import { describe, expect, it } from "vitest";
import { rng } from "../src/geometry.js";
import { TeamTracker, type PitchDetection } from "../src/track.js";

const num = (id: string) => Number(id.slice(1));

describe("team tracker on a following camera", () => {
  it("keeps numbers within 1..N through two minutes of flickering, noisy detections", () => {
    const rand = rng(3);
    const tr = new TeamTracker("A", { maxPlayers: 7, length: 55, width: 36 });
    const base = Array.from({ length: 7 }, (_, i) => ({ x: 8 + i * 6, y: 6 + (i % 4) * 7 }));
    let maxNum = 0, onEdge = 0;
    for (let k = 0; k < 240; k++) {
      const t = k * 0.5; // 2 analyzed frames per second
      const dets: PitchDetection[] = [];
      base.forEach((b, i) => {
        if (rand() < 0.45) return; // out of view or missed
        dets.push({ x: b.x + 3 * Math.sin(0.1 * t + i) + (rand() - 0.5) * 0.8, y: b.y + (rand() - 0.5) * 0.8, team: "A", score: 0.8 });
      });
      if (rand() < 0.1) dets.push({ x: rand() * 55, y: rand() * 36, team: "A", score: 0.4 }); // false alarm
      tr.update(dets, t);
      for (const p of tr.players(t)) {
        maxNum = Math.max(maxNum, num(p.id));
        if (p.x <= 0.01 || p.x >= 54.99) onEdge++;
      }
    }
    expect(maxNum).toBeLessThanOrEqual(7);
    expect(onEdge).toBe(0);
  });

  it("gives a player their old number back after 8 s off screen", () => {
    const tr = new TeamTracker("B", { maxPlayers: 11 });
    for (let k = 0; k <= 6; k++) {
      tr.update([{ x: 30, y: 20, team: "B", score: 0.9 }, { x: 60, y: 40, team: "B", score: 0.9 }], k * 0.5);
    }
    const before = tr.players(3).find((p) => p.x < 40)!.id;
    for (let k = 7; k <= 22; k++) tr.update([{ x: 60, y: 40, team: "B", score: 0.9 }], k * 0.5); // first one gone 8 s
    const gone = tr.players(11).find((p) => p.x < 40)!;
    expect(gone.visible).toBe(false);
    expect(gone.confidence).toBeGreaterThan(0.1); // still on the board, faded
    tr.update([{ x: 36, y: 22, team: "B", score: 0.9 }, { x: 60, y: 40, team: "B", score: 0.9 }], 11.5);
    expect(tr.players(11.5).find((p) => p.x < 40)!.id).toBe(before);
  });

  it("does not let a shared camera error turn into everyone gliding away", () => {
    const tr = new TeamTracker("A", { maxPlayers: 7, length: 105, width: 68 });
    // Standing players whose detections slide right 0.4 m per frame (a drifting camera)...
    for (let k = 0; k <= 8; k++) {
      tr.update([0, 1, 2].map((i) => ({ x: 40 + i * 5 + k * 0.4, y: 30, team: "A" as const, score: 0.9 })), k * 0.5);
    }
    const last = tr.players(4).map((p) => p.x);
    // ...then nobody is seen for 10 s.
    for (let k = 9; k <= 28; k++) tr.update([], k * 0.5);
    const after = tr.players(14);
    expect(after).toHaveLength(3);
    after.forEach((p, i) => {
      expect(p.x - last[i]!).toBeLessThan(1); // glides < 1 m, then stays put
      expect(p.x).toBeLessThan(104);
    });
  });

  it("shows a player as visible when they were only missed for one frame", () => {
    const tr = new TeamTracker("A");
    tr.update([{ x: 10, y: 10, team: "A", score: 0.9 }], 0);
    tr.update([{ x: 10.2, y: 10, team: "A", score: 0.9 }], 0.4);
    tr.update([], 0.8);
    expect(tr.players(0.8)[0]!.visible).toBe(true);
  });
});
