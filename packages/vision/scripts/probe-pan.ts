// Dev harness: runs the live pipeline (simple detector) on a clip from tracker/tests/make_synthetic_pan.py.
// usage: tsx scripts/probe-pan.ts <clip.mp4> <truth.json> [every=3] [seconds=20] [camEvery=every] [perTeam=11]
// Like the board: the camera is followed every camEvery frames, players detected every `every` frames.
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { BlobDetector, LivePipeline, apply, type Mat3, type Pt } from "../src/index.js";

const [clip, truthPath, everyArg, secArg, camArg, perArg] = process.argv.slice(2);
const truth = JSON.parse(readFileSync(truthPath!, "utf8"));
const every = Number(everyArg ?? 3), seconds = Number(secArg ?? 20);
const camEvery = Number(camArg ?? every), perTeam = Number(perArg ?? 11);
const [fw, fh] = truth.size as [number, number];
const L = truth.length, W = truth.width;

async function* frames() {
  const ff = spawn("ffmpeg", ["-loglevel", "error", "-i", clip!, "-f", "rawvideo", "-pix_fmt", "rgba", "-"]);
  const size = fw * fh * 4;
  let buf = Buffer.alloc(0);
  let n = 0;
  for await (const chunk of ff.stdout) {
    buf = Buffer.concat([buf, chunk]);
    while (buf.length >= size) {
      yield { n: n++, data: new Uint8Array(buf.subarray(0, size)) };
      buf = buf.subarray(size);
    }
  }
}

const det = new BlobDetector();
const pipe = new LivePipeline(det, { length: L, width: W, perTeam });
const errs: number[] = [], drifts: number[] = [];
let teamOk = 0, teamN = 0, maxNum = 0;
const q = (a: number[], p: number) => [...a].sort((x, y) => x - y)[Math.floor(p * (a.length - 1))] ?? NaN;
for await (const f of frames()) {
  const t = f.n / truth.fps;
  if (t > seconds) break;
  const img = { data: f.data, width: fw, height: fh };
  const tf = truth.frames[f.n];
  if (f.n === 0) {
    const ids = Object.keys(truth.landmarksFrame0).filter((k) => !k.startsWith("corner-n"));
    const lm: Record<string, Pt> = {};
    const { landmarks } = await import("../src/pitchModel.js");
    for (const l of landmarks(L, W)) lm[l.id] = l.pos;
    pipe.calibrate(ids.map((k) => truth.landmarksFrame0[k]), ids.map((k) => lm[k]!), img);
    continue;
  }
  const camHere = f.n % camEvery === 0;
  if (f.n % every) { if (camHere) pipe.trackCamera(img, t); continue; }
  const t0 = performance.now();
  const r = await pipe.process(img, t, { camera: camHere });
  const ms = performance.now() - t0;
  let drift = 0;
  if (r.H) {
    const Ht = tf.H as number[];
    for (const [x, y] of [[L * 0.3, W * 0.3], [L * 0.5, W * 0.5], [L * 0.7, W * 0.7], [L * 0.5, W * 0.9]] as Pt[]) {
      const [u, v] = apply(Ht as Mat3, x, y);
      if (u < 0 || v < 0 || u > fw || v > fh) continue;
      const [px, py] = apply(r.H, u, v);
      drift = Math.max(drift, Math.hypot(px - x, py - y));
    }
    drifts.push(drift);
  }
  const inFrame = tf.players.filter((p: { inFrame: boolean }) => p.inFrame).length;
  const persons = r.boxes.filter((b) => b.cls === "person").length;
  let frameErr: number[] = [];
  for (const p of r.snapshot?.players ?? []) {
    if (!p.visible || p.confidence < 0.5) continue;
    let best: { team: string; x: number; y: number } | null = null, bd = 1e9;
    for (const g of tf.players) { const d = Math.hypot(g.x - p.x, g.y - p.y); if (d < bd) { bd = d; best = g; } }
    errs.push(bd); frameErr.push(bd);
    maxNum = Math.max(maxNum, Number(p.id.slice(1)));
    teamN++; if (best?.team === p.team) teamOk++;
  }
  if (f.n % (every * 8) === 0) {
    console.log(`t=${t.toFixed(1)} ${r.status.phase} cam=${r.status.camera} fit=${r.status.lineFit?.toFixed(2) ?? "-"} drift=${drift.toFixed(2)} boxes=${persons}/${inFrame} snapPlayers=${r.snapshot?.players.filter((p) => p.visible).length ?? 0} err=${q(frameErr, 0.5).toFixed(2)} ${ms.toFixed(0)}ms`);
  }
}
console.log(JSON.stringify({ maxNum: maxNum, medianErr: q(errs, 0.5), p90: q(errs, 0.9), team: teamOk / teamN, driftMed: q(drifts, 0.5), driftMax: Math.max(...drifts), driftEnd: drifts.at(-1) }));
