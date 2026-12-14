import { describe, expect, it } from "vitest";
import { snapshotAt, type TimedSnapshot } from "../src/index.js";
import { pl, snapshot } from "./fixtures.js";

const m = (t: number, players: ReturnType<typeof pl>[], ballX: number): TimedSnapshot => ({ t, snap: snapshot(players, { x: ballX, y: 34 }, t) });

const moments: TimedSnapshot[] = [
  m(10, [pl("A1", "A", 10, 10), pl("B1", "B", 50, 50)], 20),
  m(11, [pl("A1", "A", 20, 30), pl("B1", "B", 60, 40), pl("A2", "A", 5, 5)], 30),
  m(20, [pl("A1", "A", 90, 30)], 80),
];

describe("snapshotAt", () => {
  it("returns the moment itself at its exact time", () => {
    const r = snapshotAt(moments, 10);
    expect(r.index).toBe(0);
    expect(r.snap?.players.find((p) => p.id === "A1")).toMatchObject({ x: 10, y: 10 });
  });

  it("blends positions halfway between two moments", () => {
    const r = snapshotAt(moments, 10.5);
    expect(r.mode).toBe("interpolated");
    expect(r.snap?.players.find((p) => p.id === "A1")).toMatchObject({ x: 15, y: 20 });
    expect(r.snap?.ball.x).toBeCloseTo(25);
    expect(r.snap?.t).toBe(10.5);
  });

  it("uses the nearer moment for a player missing from one side", () => {
    expect(snapshotAt(moments, 10.3).snap?.players.some((p) => p.id === "A2")).toBe(false);
    expect(snapshotAt(moments, 10.8).snap?.players.some((p) => p.id === "A2")).toBe(true);
  });

  it("does not blend across a long gap", () => {
    const r = snapshotAt(moments, 12);
    expect(r.mode).toBe("nearest");
    expect(r.index).toBe(1);
    expect(r.snap?.players.find((p) => p.id === "A1")?.x).toBe(20);
  });

  it("returns none well outside the covered time", () => {
    expect(snapshotAt(moments, 3).mode).toBe("none");
    expect(snapshotAt(moments, 25).mode).toBe("none");
    expect(snapshotAt(moments, 21).mode).toBe("nearest");
    expect(snapshotAt([], 5).mode).toBe("none");
  });

  it("does not modify its inputs", () => {
    const before = JSON.stringify(moments);
    snapshotAt(moments, 10.5);
    expect(JSON.stringify(moments)).toBe(before);
  });
});
