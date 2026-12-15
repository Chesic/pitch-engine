import { describe, expect, it } from "vitest";
import { apply, invert, rng, type Mat3 } from "../src/geometry.js";
import { goodFeatures, pyramid, toGray, trackPoints } from "../src/flow.js";
import { ransacHomography } from "../src/geometry.js";
import type { RGBAImage } from "../src/teams.js";

/** A smooth random texture, sampled through a homography (dst px -> texture coords). */
function render(w: number, h: number, Hdst2tex: Mat3): RGBAImage {
  const r = rng(42);
  const blobs = Array.from({ length: 400 }, () => [r() * 1600, r() * 900, 6 + r() * 20, r() * 255] as const);
  const data = new Uint8ClampedArray(w * h * 4);
  // Precompute texture once at 1600x900 for speed.
  const TW = 1600, TH = 900;
  const tex = new Float32Array(TW * TH).fill(60);
  for (const [bx, by, br, bv] of blobs)
    for (let y = Math.max(0, Math.floor(by - br)); y < Math.min(TH, by + br); y++)
      for (let x = Math.max(0, Math.floor(bx - br)); x < Math.min(TW, bx + br); x++)
        if ((x - bx) ** 2 + (y - by) ** 2 < br * br) tex[y * TW + x] = bv;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const [u, v] = apply(Hdst2tex, x, y);
      const ui = Math.min(TW - 1, Math.max(0, Math.round(u))), vi = Math.min(TH - 1, Math.max(0, Math.round(v)));
      const val = tex[vi * TW + ui]!;
      const i = (y * w + x) * 4;
      data[i] = data[i + 1] = data[i + 2] = val; data[i + 3] = 255;
    }
  return { data, width: w, height: h };
}

describe("optical flow camera motion", () => {
  it("recovers a pan + zoom between two frames", () => {
    const W = 960, H = 540;
    const view1: Mat3 = [1, 0, 200, 0, 1, 150, 0, 0, 1]; // frame px -> texture
    const z = 1 / 1.04; // zoom in 4%, pan 9 px right
    const view2: Mat3 = [z, 0, 209 + 480 * (1 - z), 0, z, 150 + 270 * (1 - z), 0, 0, 1];
    const f1 = render(W, H, view1), f2 = render(W, H, view2);
    const { gray: g1, scale } = toGray(f1, 480);
    const { gray: g2 } = toGray(f2, 480);
    const P = pyramid(g1, 3), Q = pyramid(g2, 3);
    const pts = goodFeatures(g1, 300, 8);
    expect(pts.length).toBeGreaterThan(80);
    const { from, to } = trackPoints(P, Q, pts);
    expect(from.length).toBeGreaterThan(50);
    const r = ransacHomography(from, to, 1.0)!;
    // True motion in small-frame px: frame1 px -> texture -> frame2 px.
    const S: Mat3 = [scale, 0, 0, 0, scale, 0, 0, 0, 1];
    const trueFull = (x: number, y: number) => { const [u, v] = apply(view1, x, y); return apply(invert(view2), u, v); };
    for (const [x, y] of [[100, 100], [400, 300], [850, 480]] as const) {
      const [sx, sy] = apply(r.H, x * scale, y * scale);
      const [tx, ty] = trueFull(x, y);
      expect(Math.hypot(sx / scale - tx, sy / scale - ty)).toBeLessThan(1.5);
    }
    void S;
  });
});
