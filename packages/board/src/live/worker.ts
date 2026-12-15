/// <reference lib="webworker" />
/**
 * Finds the players and the ball in frames, off the main thread so the video keeps playing smoothly.
 * The page only sends the next frame after a result comes back, so slow computers analyze fewer
 * frames instead of falling behind. Camera following and tracking happen elsewhere.
 */
import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { apply, BlobDetector, estimateGrass, shirtColor, YoloxDetector, type ColoredDetection, type Detector, type Lab, type Mat3 } from "@pitch-engine/vision";
import type { FromWorker, ToWorker } from "./protocol";

ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.href).href };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

let detector: Detector | null = null;
let grass: Lab = [50, -40, 30];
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
  if (d instanceof BlobDetector) d.setGrass(grass);
  return d;
}

// In a production build ONNX Runtime's helper threads load this same file; leave their messages alone.
const isOrtThread = /pthread|ort-wasm/i.test((self as unknown as { name?: string }).name ?? "");

async function onMessage(m: ToWorker) {
  try {
    switch (m.type) {
      case "init": {
        detector = await getDetector(m.detector, m.tiles);
        post({ type: "ready", detector: detector.name, threads: ort.env.wasm.numThreads ?? 1 });
        break;
      }
      case "calibrate": {
        grass = estimateGrass(pixels(m.bitmap), m.H as Mat3, m.length, m.width, grass);
        if (detector instanceof BlobDetector) detector.setGrass(grass);
        post({ type: "calibrated" });
        break;
      }
      case "frame": {
        if (!detector) { m.bitmap.close(); throw new Error("Not initialized"); }
        const t0 = performance.now();
        const img = pixels(m.bitmap);
        const H = m.H as Mat3;
        const dets = await detector.detect(img, (x, y) => {
          const [px, py] = apply(H, x, y);
          return px > -4 && px < m.length + 4 && py > -4 && py < m.width + 4;
        });
        const out: ColoredDetection[] = dets.map((d) => ({ ...d, color: d.cls === "person" ? shirtColor(img, d, grass) : null }));
        post({ type: "dets", t: m.t, dets: out, ms: performance.now() - t0, frameW: img.width, frameH: img.height });
        break;
      }
    }
  } catch (e) {
    post({ type: "error", message: (e as Error).message ?? String(e), during: m.type });
  }
}

if (!isOrtThread) self.addEventListener("message", (ev) => void onMessage((ev as MessageEvent<ToWorker>).data));
