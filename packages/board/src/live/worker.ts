/// <reference lib="webworker" />
/**
 * Runs the live vision pipeline off the main thread so the video keeps playing smoothly.
 * The page sends frames as ImageBitmaps and only sends the next one after a result comes back,
 * so slow computers analyze fewer frames instead of falling behind.
 */
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { BlobDetector, LivePipeline, YoloxDetector, type Detector, type Pt } from "@pitch-engine/vision";
import type { FromWorker, ToWorker } from "./protocol";

ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.href).href };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let pipeline: LivePipeline | null = null;
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
const detectors = new Map<string, Detector>();

const post = (m: FromWorker) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m);

function pixels(bitmap: ImageBitmap): ImageData {
  if (!canvas || canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  }
  ctx!.drawImage(bitmap, 0, 0);
  bitmap.close();
  return ctx!.getImageData(0, 0, canvas.width, canvas.height);
}

async function getDetector(kind: string, tiles: number): Promise<Detector> {
  let d = detectors.get(kind);
  if (!d) {
    if (kind === "simple") d = new BlobDetector();
    else {
      const file = kind === "yolox-nano" ? "yolox_nano.onnx" : "yolox_tiny.onnx";
      const res = await fetch(new URL(`models/${file}`, new URL(import.meta.env.BASE_URL, self.location.origin)));
      if (!res.ok) throw new Error(`Could not load the model (${res.status}). Is packages/board/public/models/${file} there?`);
      d = await YoloxDetector.create(ort, new Uint8Array(await res.arrayBuffer()));
    }
    detectors.set(kind, d);
  }
  if (d instanceof YoloxDetector) d.setTiles(tiles);
  return d;
}

// In a production build ONNX Runtime's helper threads load this same file; leave their messages alone.
const isOrtThread = /pthread|ort-wasm/i.test((self as unknown as { name?: string }).name ?? "");

async function onMessage(ev: MessageEvent<ToWorker>) {
  const m = ev.data;
  try {
    switch (m.type) {
      case "init": {
        const det = await getDetector(m.detector, m.tiles);
        if (!pipeline || pipeline.length !== m.length || pipeline.width !== m.width) {
          pipeline = new LivePipeline(det, { length: m.length, width: m.width, teamAColor: m.teamAColor });
        } else pipeline.setDetector(det);
        post({ type: "ready", detector: det.name, threads: ort.env.wasm.numThreads ?? 1 });
        break;
      }
      case "calibrate": {
        if (!pipeline) throw new Error("Not initialized");
        const r = pipeline.calibrate(m.imagePts as Pt[], m.pitchPts as Pt[], pixels(m.bitmap));
        post({ type: "calibrated", error: r.error, H: r.H });
        break;
      }
      case "frame": {
        if (!pipeline) { m.bitmap.close(); throw new Error("Not initialized"); }
        const t0 = performance.now();
        const res = await pipeline.process(pixels(m.bitmap), m.t);
        post({ type: "result", t: m.t, result: res, ms: performance.now() - t0, frameW: canvas!.width, frameH: canvas!.height });
        break;
      }
      case "attack":
        pipeline?.setAttack(m.dirA);
        break;
      case "team-color":
        pipeline?.setTeamAColor(m.color);
        break;
      case "relearn":
        pipeline?.relearnTeams();
        break;
    }
  } catch (e) {
    post({ type: "error", message: (e as Error).message ?? String(e), during: m.type });
  }
}

if (!isOrtThread) self.addEventListener("message", (ev) => void onMessage(ev as MessageEvent<ToWorker>));
