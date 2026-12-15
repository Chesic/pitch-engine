/// <reference lib="webworker" />
/**
 * Follows the camera (pan / zoom) on small frames, many times a second, independent of the slower
 * player detection. Small steps between frames are what keep the yellow lines on the real ones.
 */
import { CameraTracker, type Mat3 } from "@pitch-engine/vision";
import type { FromCamera, ToCamera } from "./protocol";

let tracker: CameraTracker | null = null;
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let players: { boxes: { x: number; y: number; w: number; h: number }[]; t: number } = { boxes: [], t: -1 };

const post = (m: FromCamera) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(m);

function pixels(bitmap: ImageBitmap): ImageData {
  if (!canvas || canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
    canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  }
  ctx!.drawImage(bitmap, 0, 0);
  bitmap.close();
  return ctx!.getImageData(0, 0, canvas.width, canvas.height);
}

// Reference pixels <-> camera-frame pixels (the camera frame is the same picture, s times as wide).
const toSmall = (H: Mat3, s: number): Mat3 => [H[0]! / s, H[1]! / s, H[2]!, H[3]! / s, H[4]! / s, H[5]!, H[6]! / s, H[7]! / s, H[8]!];
const toRef = (H: Mat3, s: number): Mat3 => [H[0]! * s, H[1]! * s, H[2]!, H[3]! * s, H[4]! * s, H[5]!, H[6]! * s, H[7]! * s, H[8]!];

function onMessage(m: ToCamera) {
  try {
    switch (m.type) {
      case "reset": {
        const img = pixels(m.bitmap);
        const s = img.width / m.refW;
        if (!tracker || tracker.length !== m.length || tracker.width !== m.width) tracker = new CameraTracker(toSmall(m.H, s), m.length, m.width);
        tracker.reset(toSmall(m.H, s), img, m.t);
        players = { boxes: [], t: -1 };
        post({ type: "camera", t: m.t, H: m.H, state: "ok", lineFit: null, ms: 0 });
        break;
      }
      case "players":
        players = m;
        break;
      case "frame": {
        if (!tracker) { m.bitmap.close(); break; }
        const t0 = performance.now();
        const img = pixels(m.bitmap);
        const s = img.width / m.refW;
        // After a seek the last frame is no help for measuring motion: start from this one and let the lines re-lock.
        if (m.jump) tracker.reset(tracker.homography, img, m.t);
        // Player boxes from a recent detection, grown a little because they're a moment old.
        const recent = Math.abs(m.t - players.t) < 0.6 ? players.boxes : [];
        const boxes = recent.map((b) => ({ x: (b.x - b.w * 0.25) * s, y: (b.y - b.h * 0.1) * s, w: b.w * 1.5 * s, h: b.h * 1.2 * s }));
        const r = tracker.update(img, m.t, boxes);
        post({ type: "camera", t: m.t, H: toRef(r.H, s), state: r.state, lineFit: r.lineFit ?? tracker.lastFit, ms: performance.now() - t0, debug: r.debug });
        break;
      }
    }
  } catch (e) {
    post({ type: "error", message: (e as Error).message ?? String(e), during: m.type });
  }
}

self.addEventListener("message", (ev) => onMessage((ev as MessageEvent<ToCamera>).data));
