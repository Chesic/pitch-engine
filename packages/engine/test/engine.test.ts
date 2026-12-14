import { describe, expect, it } from "vitest";
import {
  analyze,
  findActivePlayers,
  MomentumTracker,
  pitchControlAt,
  positionValue,
  riskLambda,
  withParams,
} from "../src/index.js";
import { buildUpScene, counterAttackScene, pl, snapshot } from "./fixtures.js";

describe("pitch control", () => {
  it("gives about 50/50 when two equal players are the same distance from the target", () => {
    const s = snapshot([pl("a", "A", 40, 34), pl("b", "B", 60, 34)], { x: 50, y: 10 });
    const r = pitchControlAt({ x: 50, y: 34 }, s, "A", withParams({ kappaDef: 1 }));
    expect(r.team).toBeCloseTo(0.5, 2);
    expect(r.team + r.opponent).toBeCloseTo(1, 5);
  });

  it("favors the closer team", () => {
    const s = snapshot([pl("a", "A", 48, 34), pl("b", "B", 70, 34)], { x: 50, y: 10 });
    expect(pitchControlAt({ x: 50, y: 34 }, s, "A", withParams()).team).toBeGreaterThan(0.9);
  });

  it("counts low-confidence (estimated) players for less", () => {
    const sure = snapshot([pl("a", "A", 45, 34), pl("b", "B", 55, 34)], { x: 50, y: 10 });
    const unsure = snapshot([pl("a", "A", 45, 34), pl("b", "B", 55, 34, { confidence: 0.2, visible: false })], { x: 50, y: 10 });
    const p = withParams();
    expect(pitchControlAt({ x: 50, y: 34 }, unsure, "A", p).team).toBeGreaterThan(pitchControlAt({ x: 50, y: 34 }, sure, "A", p).team);
  });
});

describe("position value", () => {
  it("rises toward the goal a team attacks", () => {
    const s = counterAttackScene();
    const far = positionValue({ x: 30, y: 34 }, "A", s);
    const mid = positionValue({ x: 80, y: 34 }, "A", s);
    const box = positionValue({ x: 94, y: 34 }, "A", s);
    expect(far).toBeLessThan(mid);
    expect(mid).toBeLessThan(box);
    expect(positionValue({ x: 94, y: 34 }, "B", s)).toBeLessThan(far);
  });
});

describe("active players", () => {
  it("leaves out players far from the play", () => {
    const s = counterAttackScene();
    const ids = findActivePlayers(s, "A", withParams()).map((a) => a.id);
    expect(ids).toContain("a8");
    expect(ids).toContain("a9");
    expect(ids).not.toContain("a1"); // own goalkeeper, 65 m away
  });
});

describe("best option", () => {
  it("finds the unmarked striker (to feet or into the space in front of him)", () => {
    const a = analyze(counterAttackScene(), { topN: 5 });
    expect(a.carrier?.id).toBe("a8");
    const best = a.options[0]!;
    expect(best.kind === "pass" || best.kind === "pass_space").toBe(true);
    expect(Math.hypot(best.target.x - 92, best.target.y - 36)).toBeLessThan(6);
  });

  it("plays safe when protecting a lead and takes risks when chasing a goal", () => {
    const s = buildUpScene();
    const safe = analyze(s, { riskAppetite: 0 }).options[0]!;
    const balanced = analyze(s, { riskAppetite: 0.5 }).options[0]!;
    const bold = analyze(s, { riskAppetite: 1 }).options[0]!;
    expect(safe.pSuccess).toBeGreaterThanOrEqual(balanced.pSuccess);
    expect(safe.pSuccess).toBeGreaterThan(bold.pSuccess);
    expect(bold.valueIfSuccess).toBeGreaterThan(safe.valueIfSuccess);
  });

  it("maps the risk slider to lambda", () => {
    expect(riskLambda(0)).toBe(4);
    expect(riskLambda(0.5)).toBe(1);
    expect(riskLambda(1)).toBe(0);
  });

  it("gives every option a sensible probability, value and risk", () => {
    for (const o of analyze(counterAttackScene(), { topN: 50 }).options) {
      expect(o.pSuccess).toBeGreaterThanOrEqual(0);
      expect(o.pSuccess).toBeLessThanOrEqual(1);
      expect(o.risk).toBeGreaterThanOrEqual(0);
      expect(o.expectedValue).toBeCloseTo(o.pSuccess * o.valueIfSuccess - o.risk, 9);
    }
  });
});

describe("momentum", () => {
  it("smooths toward a constant threat with the chosen time constant", () => {
    const m = new MomentumTracker(10);
    m.push(0, { A: 0, B: 0 }, 1);
    let last = m.push(10, { A: 1, B: 0 }, 1);
    expect(last.A).toBeCloseTo(1 - Math.exp(-1), 5);
    for (let t = 11; t <= 100; t++) last = m.push(t, { A: 1, B: 0 }, 1);
    expect(last.net).toBeGreaterThan(0.99);
  });

  it("gives the attacking team the higher threat", () => {
    const a = analyze(counterAttackScene());
    expect(a.threat.A).toBeGreaterThan(a.threat.B);
  });
});

describe("performance", () => {
  it("analyzes a full 22-player snapshot quickly", () => {
    const players = [];
    for (let i = 0; i < 11; i++) players.push(pl(`a${i}`, "A", 10 + i * 8, 5 + ((i * 6) % 60)));
    for (let i = 0; i < 11; i++) players.push(pl(`b${i}`, "B", 14 + i * 8, 8 + ((i * 7) % 58)));
    const s = snapshot(players, { x: 50, y: 41, owner: "a5" });
    analyze(s); // warm up
    const t0 = performance.now();
    for (let i = 0; i < 10; i++) analyze(s, { topN: 3 });
    const ms = (performance.now() - t0) / 10;
    expect(ms).toBeLessThan(200);
  });
});
