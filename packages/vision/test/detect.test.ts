import { describe, expect, it } from "vitest";
import { BlobDetector, nms, YoloxDetector, type Detection } from "../src/detect.js";
import { apply, invert, type Mat3, type Pt } from "../src/geometry.js";
import { coarseRelock, refineWithLines } from "../src/lines.js";
import { LineIndex, lineModel } from "../src/pitchModel.js";
import { rgbToLab } from "../src/teams.js";

function image(w: number, h: number, rgb: [number, number, number]) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let i = 0; i < w * h; i++) data.set([...rgb, 255], i * 4);
  const fill = (x0: number, y0: number, x1: number, y1: number, c: [number, number, number]) => {
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) data.set([...c, 255], (y * w + x) * 4);
  };
  return { img: { data, width: w, height: h }, fill };
}

describe("simple detector", () => {
  it("keeps players standing on a white line apart, and finds the ball", async () => {
    const grass: [number, number, number] = [50, 120, 55];
    const { img, fill } = image(320, 180, grass);
    fill(0, 100, 320, 103, [235, 235, 235]); // a pitch line
    fill(96, 80, 104, 104, [200, 40, 40]); // player 1, feet on the line
    fill(196, 80, 204, 104, [40, 60, 200]); // player 2
    fill(258, 138, 262, 142, [250, 250, 250]); // ball
    const d = new BlobDetector();
    d.setGrass(rgbToLab(...grass));
    const dets = await d.detect(img);
    expect(dets.filter((x) => x.cls === "person")).toHaveLength(2);
    expect(dets.filter((x) => x.cls === "ball")).toHaveLength(1);
  });
});

describe("YOLOX helpers", () => {
  it("tiles cover the whole frame", () => {
    const det = Object.create(YoloxDetector.prototype) as YoloxDetector;
    (det as unknown as { opts: { tilesAcross: number } }).opts = { tilesAcross: 3 };
    const tiles = det.tiles(1280, 720);
    expect(Math.min(...tiles.map((t) => t.x))).toBe(0);
    expect(Math.max(...tiles.map((t) => t.x + t.size))).toBeGreaterThanOrEqual(1280);
    expect(Math.max(...tiles.map((t) => t.y + t.size))).toBeGreaterThanOrEqual(720);
  });

  it("NMS merges a player cut in two by a tile edge", () => {
    const a: Detection = { x: 100, y: 100, w: 20, h: 60, score: 0.9, cls: "person" };
    const b: Detection = { x: 102, y: 100, w: 10, h: 58, score: 0.5, cls: "person" };
    const ball: Detection = { x: 105, y: 150, w: 5, h: 5, score: 0.4, cls: "ball" };
    expect(nms([a, b, ball])).toEqual([a, ball]);
  });
});

// A follow-cam like Veo: elevated behind the near touchline, horizon in the top of the frame.
function cameraH(L: number, W: number, targetX: number): Mat3 {
  const cam = [L / 2, W + 14, 9], tgt = [targetX, W / 2, 0];
  const z = tgt.map((v, i) => v - cam[i]!); const zn = Math.hypot(...z); const zz = z.map((v) => v / zn);
  let x = [zz[1]!, -zz[0]!, 0]; const xn = Math.hypot(...x); x = x.map((v) => v / xn);
  const y = [zz[1]! * x[2]! - zz[2]! * x[1]!, zz[2]! * x[0]! - zz[0]! * x[2]!, zz[0]! * x[1]! - zz[1]! * x[0]!];
  const f = 950, R = [x, y, zz];
  const t = R.map((r) => -(r[0]! * cam[0]! + r[1]! * cam[1]! + r[2]! * cam[2]!));
  const K = [[f, 0, 640], [0, f, 360], [0, 0, 1]];
  const P = K.map((k) => [0, 1, 2, 3].map((c) => k.reduce((s, kv, i) => s + kv * (c < 3 ? R[i]![c]! : t[i]!), 0)));
  const pitchToImg: Mat3 = [P[0]![0]!, P[0]![1]!, P[0]![3]!, P[1]![0]!, P[1]![1]!, P[1]![3]!, P[2]![0]!, P[2]![1]!, P[2]![3]!];
  return invert(pitchToImg);
}

describe("line refinement", () => {
  it("corrects drift with a follow-cam view that includes the horizon", () => {
    const L = 55, W = 36;
    const trueH = cameraH(L, W, 20); // image -> pitch
    const toImg = invert(trueH);
    const pixels: Pt[] = [];
    for (const line of lineModel(L, W)) {
      for (let i = 0; i < line.length - 1; i++) {
        for (let k = 0; k < 20; k++) {
          const u = k / 20;
          const [px, py] = apply(toImg, line[i]![0] + (line[i + 1]![0] - line[i]![0]) * u, line[i]![1] + (line[i + 1]![1] - line[i]![1]) * u);
          if (px > 0 && py > 0 && px < 1280 && py < 720) pixels.push([px, py]);
        }
      }
    }
    // The tracked camera has drifted ~1 m.
    const drift: Mat3 = [1, 0, 0.8, 0, 1, -0.6, 0, 0, 1];
    const drifted = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => drift[r * 3]! * trueH[c]! + drift[r * 3 + 1]! * trueH[3 + c]! + drift[r * 3 + 2]! * trueH[6 + c]!)) as Mat3;
    const res = refineWithLines(drifted, pixels, new LineIndex(L, W), 1280, 720);
    expect(res).not.toBeNull();
    for (const p of [[400, 500], [640, 400], [900, 600]] as Pt[]) {
      const a = apply(res!.H, p[0], p[1]), b = apply(trueH, p[0], p[1]);
      expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeLessThan(0.3);
    }
  });

  it("re-locks after a 6 m drift that ICP alone can't pull back", () => {
    const L = 55, W = 36;
    const trueH = cameraH(L, W, 20);
    const toImg = invert(trueH);
    const pixels: Pt[] = [];
    for (const line of lineModel(L, W)) {
      for (let i = 0; i < line.length - 1; i++) {
        for (let k = 0; k < 20; k++) {
          const u = k / 20;
          const [px, py] = apply(toImg, line[i]![0] + (line[i + 1]![0] - line[i]![0]) * u, line[i]![1] + (line[i + 1]![1] - line[i]![1]) * u);
          if (px > 0 && py > 0 && px < 1280 && py < 720) pixels.push([px, py]);
        }
      }
    }
    // The camera panned 180 px further than we followed: about 6 m on the pitch.
    const drifted: Mat3 = [0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => [trueH[r * 3]!, trueH[r * 3 + 1]!, trueH[r * 3 + 2]!].reduce((s, v, i) => s + v * ([[1, 0, 180], [0, 1, 0], [0, 0, 1]] as number[][])[i]![c]!, 0))) as Mat3;
    const idx = new LineIndex(L, W);
    const err = (H: Mat3) => Math.max(...([[400, 500], [640, 400], [900, 600]] as Pt[]).map((p) => {
      const a = apply(H, p[0], p[1]), b = apply(trueH, p[0], p[1]);
      return Math.hypot(a[0] - b[0], a[1] - b[1]);
    }));
    expect(err(drifted)).toBeGreaterThan(4);
    const c = coarseRelock(drifted, pixels, idx, 1280, 720);
    const res = refineWithLines(c.H, pixels, idx, 1280, 720, 12);
    expect(res).not.toBeNull();
    expect(err(res!.H)).toBeLessThan(0.3);
  });
});
