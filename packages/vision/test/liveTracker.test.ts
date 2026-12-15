import { describe, expect, it } from "vitest";
import { LiveTracker, type ColoredDetection, type Mat3 } from "../src/index.js";

// Image pixels == pitch decimeters: H scales by 0.1.
const H: Mat3 = [0.1, 0, 0, 0, 0.1, 0, 0, 0, 1];
const red: [number, number, number] = [50, 60, 40], blue: [number, number, number] = [40, 10, -50];
const det = (x: number, y: number, color: [number, number, number]): ColoredDetection =>
  ({ x: x * 10 - 5, y: y * 10 - 20, w: 10, h: 20, score: 0.9, cls: "person", color });
const frame = (dx = 0) => [
  ...[20, 30, 40].map((x, i) => det(x + dx, 20 + i * 10, red)),
  ...[60, 70, 80].map((x, i) => det(x + dx, 25 + i * 10, blue)),
  { x: 495, y: 335, w: 4, h: 4, score: 0.8, cls: "ball" as const, color: null },
];

describe("LiveTracker", () => {
  it("learns teams, then tracks with numbers 1..perTeam", () => {
    const lt = new LiveTracker({ length: 105, width: 68, perTeam: 5 });
    let snap = null;
    for (let i = 0; i < 40; i++) snap = lt.update(frame(), H, i * 0.5, "ok", 0.9).snapshot;
    expect(snap).not.toBeNull();
    const nums = snap!.players.map((p) => Number(p.id.slice(1)));
    expect(Math.max(...nums)).toBeLessThanOrEqual(5);
    expect(snap!.players.filter((p) => p.visible)).toHaveLength(6);
  });

  it("holds positions while the camera is unsure and starts over after a seek", () => {
    const lt = new LiveTracker({ length: 105, width: 68, perTeam: 5 });
    for (let i = 0; i < 40; i++) lt.update(frame(), H, i * 0.5, "ok", 0.9);
    // A wrong camera would put everyone 20 m to the right: not taken while unsure.
    const held = lt.update(frame(20), H, 20.5, "uncertain", 0.2).snapshot!;
    expect(Math.max(...held.players.map((p) => p.x))).toBeLessThan(85);
    expect(held.players.every((p) => !p.visible)).toBe(true);
    // Seek back: old tracks are dropped, numbers start from 1 again.
    const after = lt.update(frame(), H, 3, "ok", 0.9);
    expect(after.snapshot?.players.length ?? 0).toBe(0);
  });
});
