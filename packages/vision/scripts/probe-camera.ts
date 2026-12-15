// Dev harness: runs only the camera tracker on a synthetic clip at a chosen rate and prints the drift.
// usage: tsx scripts/probe-camera.ts <clip.mp4> <truth.json> [every=2] [seconds=30] [camWidth=640]
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { CameraTracker, LineIndex, apply, fitHomography, invert, landmarks, lineFit, linePixels, type Mat3, type Pt } from "../src/index.js";

const [clip, truthPath, everyArg, secArg, widthArg] = process.argv.slice(2);
const truth = JSON.parse(readFileSync(truthPath!, "utf8"));
const every = Number(everyArg ?? 2), seconds = Number(secArg ?? 30), camW = Number(widthArg ?? 640);
const [fw, fh] = truth.size as [number, number];
const s = camW / fw, cw = camW, ch = Math.round(fh * s);
const L = truth.length, W = truth.width;

async function* frames() {
  const ff = spawn("ffmpeg", ["-loglevel", "error", "-i", clip!, "-vf", `scale=${cw}:${ch}`, "-f", "rawvideo", "-pix_fmt", "rgba", "-"]);
  const size = cw * ch * 4;
  let buf = Buffer.alloc(0), n = 0;
  for await (const chunk of ff.stdout) {
    buf = Buffer.concat([buf, chunk]);
    while (buf.length >= size) { yield { n: n++, data: new Uint8Array(buf.subarray(0, size)) }; buf = buf.subarray(size); }
  }
}

const lm: Record<string, Pt> = {};
for (const l of landmarks(L, W)) lm[l.id] = l.pos;
let cam: CameraTracker | null = null;
const idx = new LineIndex(L, W);
const drifts: number[] = [];
const states: Record<string, number> = {};
let ms = 0, nUp = 0;
for await (const f of frames()) {
  const t = f.n / truth.fps;
  if (t > seconds) break;
  const img = { data: f.data, width: cw, height: ch };
  if (f.n === 0) {
    const ids = Object.keys(truth.landmarksFrame0);
    const H = fitHomography(ids.map((k) => [truth.landmarksFrame0[k][0] * s, truth.landmarksFrame0[k][1] * s] as Pt), ids.map((k) => lm[k]!));
    cam = new CameraTracker(H, L, W);
    cam.reset(H, img);
    continue;
  }
  if (f.n % every) continue;
  const t0 = performance.now();
  const r = cam!.update(img, t, []);
  ms += performance.now() - t0; nUp++;
  states[r.state] = (states[r.state] ?? 0) + 1;
  const Ht = truth.frames[f.n].H as Mat3;
  let drift = 0;
  for (const [x, y] of [[L * 0.3, W * 0.3], [L * 0.5, W * 0.5], [L * 0.7, W * 0.7], [L * 0.5, W * 0.9]] as Pt[]) {
    const [u, v] = apply(Ht, x, y);
    if (u < 0 || v < 0 || u > fw || v > fh) continue;
    const [px, py] = apply(r.H, u * s, v * s);
    drift = Math.max(drift, Math.hypot(px - x, py - y));
  }
  drifts.push(drift);
  if (process.env.TRACE && drift > 1.5 && r.debug?.linePixels !== undefined) {
    // How would the true camera score on this frame's line pixels?
    const Hi = invert(Ht);
    const Htrue: Mat3 = [Hi[0]! / s, Hi[1]! / s, Hi[2]!, Hi[3]! / s, Hi[4]! / s, Hi[5]!, Hi[6]! / s, Hi[7]! / s, Hi[8]!];
    const px = linePixels(img, 2, [], (x, y) => { const [a, b] = apply(Htrue, x, y); return a > -4 && a < L + 4 && b > -4 && b < W + 4; });
    const pxOurs = linePixels(img, 2, [], (x, y) => { const [a, b] = apply(r.H, x, y); return a > -8 && a < L + 8 && b > -8 && b < W + 8; });
    (r.debug as Record<string, number>).fitTrue = Number(lineFit(Htrue, px, idx).toFixed(2));
    (r.debug as Record<string, number>).trueOnOurPx = Number(lineFit(Htrue, pxOurs, idx).toFixed(2));
  }
  if (process.env.TRACE ? r.debug?.linePixels !== undefined : f.n % (every * 25) === 0) console.log(`t=${t.toFixed(1)} ${r.state} tracked=${r.tracked} fit=${r.lineFit?.toFixed(2) ?? "-"} drift=${drift.toFixed(2)}${r.debug ? " " + JSON.stringify(r.debug) : ""}`);
}
const q = (a: number[], p: number) => [...a].sort((x, y) => x - y)[Math.floor(p * (a.length - 1))] ?? NaN;
console.log(JSON.stringify({ driftMed: q(drifts, 0.5), driftP90: q(drifts, 0.9), driftMax: Math.max(...drifts), states, msPerUpdate: ms / nUp }));
