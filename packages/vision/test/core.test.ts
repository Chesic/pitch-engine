import { describe, expect, it } from "vitest";
import { apply, fitHomography, invert, mul, ransacHomography, type Mat3, type Pt } from "../src/geometry.js";
import { landmarks, lineModel, nearestOnLines } from "../src/pitchModel.js";
import { hexToLab, kmeans, TeamClassifier, type Lab } from "../src/teams.js";
import { TeamTracker } from "../src/track.js";

// A realistic camera: image pixels -> pitch meters.
const TRUE_H: Mat3 = fitHomography(
  [[240, 170], [1040, 170], [1240, 680], [40, 680]],
  [[0, 0], [55, 0], [55, 36], [0, 36]],
);

describe("homography", () => {
  it("maps known points to within 1 cm", () => {
    const H = fitHomography([[240, 170], [1040, 170], [1240, 680], [40, 680], [640, 170]], [[0, 0], [55, 0], [55, 36], [0, 36], [27.5, 0]]);
    for (const [img, pitch] of [[[240, 170], [0, 0]], [[1240, 680], [55, 36]]] as [Pt, Pt][]) {
      const [x, y] = apply(H, img[0], img[1]);
      expect(Math.hypot(x - pitch[0], y - pitch[1])).toBeLessThan(0.01);
    }
  });

  it("inverts and composes", () => {
    const I = mul(TRUE_H, invert(TRUE_H));
    const [x, y] = apply(I, 123, 456);
    expect(x).toBeCloseTo(123, 6);
    expect(y).toBeCloseTo(456, 6);
  });

  it("ignores outliers with RANSAC", () => {
    const src: Pt[] = [], dst: Pt[] = [];
    for (let i = 0; i < 60; i++) {
      const p: Pt = [100 + (i * 37) % 1000, 200 + (i * 53) % 450];
      src.push(p);
      const q = apply(TRUE_H, p[0], p[1]);
      dst.push(i % 5 === 0 ? [q[0] + 8, q[1] - 6] : q); // 20% bad matches
    }
    const r = ransacHomography(src, dst, 0.3)!;
    expect(r.inlierCount).toBe(48);
    const [x, y] = apply(r.H, 640, 400);
    const [tx, ty] = apply(TRUE_H, 640, 400);
    expect(Math.hypot(x - tx, y - ty)).toBeLessThan(0.01);
  });
});

describe("pitch model", () => {
  it("has the landmarks a user needs, inside the pitch", () => {
    const lm = landmarks(105, 68);
    expect(lm.length).toBeGreaterThanOrEqual(20);
    for (const l of lm) {
      expect(l.pos[0]).toBeGreaterThanOrEqual(0);
      expect(l.pos[0]).toBeLessThanOrEqual(105);
    }
  });
  it("finds the nearest line", () => {
    const r = nearestOnLines([52, 10], lineModel(105, 68));
    expect(r.point[0]).toBeCloseTo(52.5); // the halfway line
    expect(r.dist).toBeCloseTo(0.5);
  });
});

describe("team split", () => {
  const red = hexToLab("#d62828"), blue = hexToLab("#1d4ed8"), yellow = hexToLab("#facc15");
  const jitter = (c: Lab, i: number): Lab => [c[0] + ((i * 7) % 5) - 2, c[1] + ((i * 3) % 5) - 2, c[2] + ((i * 11) % 5) - 2];
  const samples: Lab[] = [];
  for (let i = 0; i < 40; i++) samples.push(jitter(red, i), jitter(blue, i));
  for (let i = 0; i < 8; i++) samples.push(jitter(yellow, i));

  it("finds the three color groups", () => {
    const { sizes } = kmeans(samples, 3);
    expect([...sizes].sort((a, b) => a - b)).toEqual([8, 40, 40]);
  });

  it("puts my team color in team A and ignores the referee", () => {
    const tc = new TeamClassifier(samples, "#cc2222");
    expect(tc.classify(red)).toBe("A");
    expect(tc.classify(blue)).toBe("B");
    expect(tc.classify(yellow)).toBeNull();
  });
});

describe("tracker", () => {
  it("keeps the same id while a player moves and fades them out when unseen", () => {
    const tr = new TeamTracker("A");
    for (let k = 0; k <= 10; k++) tr.update([{ x: 10 + k * 0.5, y: 20, team: "A", score: 0.9 }], k * 0.2);
    let ps = tr.players(2, 105, 68);
    expect(ps).toHaveLength(1);
    expect(ps[0]!.id).toBe("A1");
    expect(ps[0]!.vx).toBeGreaterThan(1.5); // ~2.5 m/s
    tr.update([], 3);
    ps = tr.players(3, 105, 68);
    expect(ps[0]!.visible).toBe(false);
    expect(ps[0]!.confidence).toBeLessThan(0.6);
    expect(ps[0]!.x).toBeGreaterThan(15); // predicted forward
    tr.update([{ x: ps[0]!.x + 0.5, y: 20, team: "A", score: 0.9 }], 3.2);
    expect(tr.players(3.2, 105, 68)[0]!.id).toBe("A1");
  });
});
