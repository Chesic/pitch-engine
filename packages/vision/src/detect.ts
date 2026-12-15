/**
 * Player and ball detectors. Both return boxes in the frame's pixel coordinates.
 * - YoloxDetector: the YOLOX AI model (Apache-2.0) via ONNX Runtime Web, run on
 *   overlapping tiles so small, distant players are still found.
 * - BlobDetector: no AI. Finds non-grass blobs on the pitch. Fast, but merges
 *   players who overlap and is fooled by anything that isn't grass.
 */
import type { RGBAImage } from "./teams.js";
import { labDist, rgbToLab, type Lab } from "./teams.js";

export interface Detection {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
  cls: "person" | "ball";
}

export interface Detector {
  readonly name: string;
  detect(img: RGBAImage, inside?: (x: number, y: number) => boolean): Promise<Detection[]>;
}

function iou(a: Detection, b: Detection): number {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
}

/** Non-maximum suppression per class (also merges boxes cut in two by tile edges). */
export function nms(dets: Detection[], thr = 0.45): Detection[] {
  const out: Detection[] = [];
  for (const d of [...dets].sort((a, b) => b.score - a.score)) {
    if (out.every((o) => o.cls !== d.cls || (iou(o, d) < thr && !contains(o, d)))) out.push(d);
  }
  return out;
}
function contains(a: Detection, b: Detection): boolean {
  // b mostly inside a (a player split by a tile border)
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter > 0.7 * b.w * b.h;
}

// ---------------------------------------------------------------- YOLOX

/** Minimal slice of onnxruntime-web we use, so this file has no hard dependency on it. */
export interface OrtLike {
  Tensor: new (type: "float32", data: Float32Array, dims: number[]) => unknown;
  InferenceSession: { create(model: string | ArrayBuffer | Uint8Array, opts?: unknown): Promise<OrtSession> };
}
interface OrtSession {
  inputNames: readonly string[];
  run(feeds: Record<string, unknown>): Promise<Record<string, { data: unknown; dims: readonly number[] }>>;
}

const COCO_PERSON = 0;
const COCO_BALL = 32;

export interface YoloxOptions {
  /** Tiles across the frame width: 1 = fastest, 2 = balanced, 3 = best for small players. */
  tilesAcross?: number;
  personThreshold?: number;
  ballThreshold?: number;
  executionProviders?: string[];
}

export class YoloxDetector implements Detector {
  readonly name = "YOLOX";
  private session!: OrtSession;
  private size = 416;

  private constructor(private ort: OrtLike, private opts: Required<Omit<YoloxOptions, "executionProviders">>) {}

  static async create(ort: OrtLike, model: string | ArrayBuffer | Uint8Array, opts: YoloxOptions = {}): Promise<YoloxDetector> {
    const d = new YoloxDetector(ort, {
      tilesAcross: opts.tilesAcross ?? 2,
      personThreshold: opts.personThreshold ?? 0.3,
      ballThreshold: opts.ballThreshold ?? 0.15,
    });
    d.session = await ort.InferenceSession.create(model, { executionProviders: opts.executionProviders ?? ["wasm"] });
    return d;
  }

  setTiles(n: number) {
    this.opts.tilesAcross = Math.max(1, Math.min(4, Math.round(n)));
  }

  /** Tile layout in frame pixels: overlapping squares covering the frame. */
  tiles(w: number, h: number): { x: number; y: number; size: number }[] {
    const across = this.opts.tilesAcross;
    if (across === 1) return [{ x: 0, y: 0, size: Math.max(w, h) }];
    const size = Math.ceil((w / across) * 1.15); // 15% overlap
    const down = Math.max(1, Math.ceil(h / size - 0.15));
    const out: { x: number; y: number; size: number }[] = [];
    for (let r = 0; r < down; r++)
      for (let c = 0; c < across; c++) {
        const x = across === 1 ? 0 : Math.round((c * (w - size)) / (across - 1));
        const y = down === 1 ? 0 : Math.round((r * (h - size)) / (down - 1));
        out.push({ x: Math.max(0, x), y: Math.max(0, y), size });
      }
    return out;
  }

  async detect(img: RGBAImage): Promise<Detection[]> {
    const all: Detection[] = [];
    for (const tile of this.tiles(img.width, img.height)) all.push(...(await this.detectTile(img, tile)));
    return nms(all);
  }

  private async detectTile(img: RGBAImage, tile: { x: number; y: number; size: number }): Promise<Detection[]> {
    const S = this.size;
    const r = S / tile.size;
    const input = new Float32Array(3 * S * S).fill(114);
    const plane = S * S;
    const maxX = Math.min(S, Math.floor((img.width - tile.x) * r));
    const maxY = Math.min(S, Math.floor((img.height - tile.y) * r));
    // Bilinear resampling (nearest-neighbour loses small things like the ball).
    const iw = img.width, ih = img.height, src = img.data;
    for (let y = 0; y < maxY; y++) {
      const fy = Math.min(ih - 1, Math.max(0, tile.y + (y + 0.5) / r - 0.5));
      const y0 = Math.floor(fy), y1 = Math.min(ih - 1, y0 + 1), wy = fy - y0;
      for (let x = 0; x < maxX; x++) {
        const fx = Math.min(iw - 1, Math.max(0, tile.x + (x + 0.5) / r - 0.5));
        const x0 = Math.floor(fx), x1 = Math.min(iw - 1, x0 + 1), wx = fx - x0;
        const a = (y0 * iw + x0) * 4, b = (y0 * iw + x1) * 4, c = (y1 * iw + x0) * 4, d = (y1 * iw + x1) * 4;
        const w00 = (1 - wx) * (1 - wy), w01 = wx * (1 - wy), w10 = (1 - wx) * wy, w11 = wx * wy;
        const o = y * S + x;
        // YOLOX expects BGR, 0..255
        input[o] = src[a + 2]! * w00 + src[b + 2]! * w01 + src[c + 2]! * w10 + src[d + 2]! * w11;
        input[plane + o] = src[a + 1]! * w00 + src[b + 1]! * w01 + src[c + 1]! * w10 + src[d + 1]! * w11;
        input[2 * plane + o] = src[a]! * w00 + src[b]! * w01 + src[c]! * w10 + src[d]! * w11;
      }
    }
    const feeds = { [this.session.inputNames[0]!]: new this.ort.Tensor("float32", input, [1, 3, S, S]) };
    const out = Object.values(await this.session.run(feeds))[0]!;
    const data = out.data as Float32Array;
    const n = out.dims[1]!, k = out.dims[2]!;
    const dets: Detection[] = [];
    let row = 0;
    for (const stride of [8, 16, 32]) {
      const gs = S / stride;
      for (let gy = 0; gy < gs; gy++)
        for (let gx = 0; gx < gs; gx++, row++) {
          if (row >= n) break;
          const o = row * k;
          const obj = data[o + 4]!;
          if (obj < 0.05) continue;
          const pPerson = obj * data[o + 5 + COCO_PERSON]!;
          const pBall = obj * data[o + 5 + COCO_BALL]!;
          let cls: Detection["cls"] | null = null, score = 0;
          if (pPerson >= this.opts.personThreshold) { cls = "person"; score = pPerson; }
          if (pBall >= this.opts.ballThreshold && pBall > score) { cls = "ball"; score = pBall; }
          if (!cls) continue;
          const cx = (data[o]! + gx) * stride, cy = (data[o + 1]! + gy) * stride;
          const bw = Math.exp(data[o + 2]!) * stride, bh = Math.exp(data[o + 3]!) * stride;
          dets.push({ x: tile.x + (cx - bw / 2) / r, y: tile.y + (cy - bh / 2) / r, w: bw / r, h: bh / r, score, cls });
        }
    }
    return dets;
  }
}

// ---------------------------------------------------------------- blob detector

export class BlobDetector implements Detector {
  readonly name = "Simple (no AI)";
  private grass: Lab | null = null;

  setGrass(grass: Lab) {
    this.grass = grass;
  }

  async detect(img: RGBAImage, inside?: (x: number, y: number) => boolean): Promise<Detection[]> {
    if (!this.grass) return [];
    const step = Math.max(1, Math.round(img.width / 640));
    const w = Math.floor(img.width / step), h = Math.floor(img.height / step);
    // Two masks: "not grass and not white" for players, "white" for the ball. Keeping white out of
    // the player mask stops the painted lines from gluing players together into one blob.
    const body = new Uint8Array(w * h);
    const white = new Uint8Array(w * h);
    // Look from a head's height above the pitch's top edge down to its bottom edge, per column:
    // a far player's head is above the far touchline in the picture. Feet are checked below.
    const top = new Int32Array(w).fill(0), bottom = new Int32Array(w).fill(h - 1);
    if (inside) {
      const allowance = Math.round(h * 0.07);
      for (let x = 0; x < w; x++) {
        let first = -1, last = -1;
        for (let y = 0; y < h; y += 2) if (inside(x * step, y * step)) { if (first < 0) first = y; last = y; }
        if (first < 0) { top[x] = h; bottom[x] = -1; } else { top[x] = Math.max(0, first - allowance); bottom[x] = Math.min(h - 1, last + 2); }
      }
    }
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const fx = x * step, fy = y * step;
        if (y < top[x]! || y > bottom[x]!) continue;
        const i = (fy * img.width + fx) * 4;
        const r = img.data[i]!, g = img.data[i + 1]!, b = img.data[i + 2]!;
        const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
        if (mn > 175 && mx - mn < 45) { white[y * w + x] = 1; continue; }
        if (labDist(rgbToLab(r, g, b), this.grass) >= 22) body[y * w + x] = 1;
      }
    const minSide = Math.max(3, h / 60);
    const dets: Detection[] = [];
    for (const c of components(body, w, h)) {
      const footX = (c.x + c.w / 2) * step, footY = (c.y + c.h) * step;
      if (inside && !inside(footX, footY)) continue;
      if (c.h >= minSide * 1.6 && c.h >= 0.9 * c.w && c.w >= Math.max(3, 0.2 * c.h) && c.area >= 0.25 * c.w * c.h) {
        dets.push({ x: c.x * step, y: c.y * step, w: c.w * step, h: c.h * step, score: 0.6, cls: "person" });
      }
    }
    for (const c of components(white, w, h)) {
      const ratio = c.w / c.h;
      if (inside && !inside((c.x + c.w / 2) * step, (c.y + c.h) * step)) continue;
      if (c.area >= 3 && c.w <= minSide * 1.5 && c.h <= minSide * 1.5 && ratio > 0.5 && ratio < 2 && c.area >= 0.45 * c.w * c.h) {
        dets.push({ x: c.x * step, y: c.y * step, w: c.w * step, h: c.h * step, score: 0.5, cls: "ball" });
      }
    }
    return dets;
  }
}

/** Connected components (4-neighbour) of a 0/1 mask, as bounding boxes with pixel counts. */
function components(mask: Uint8Array, w: number, h: number): { x: number; y: number; w: number; h: number; area: number }[] {
  const seen = new Uint8Array(w * h);
  const out: { x: number; y: number; w: number; h: number; area: number }[] = [];
  const stack: number[] = [];
  for (let s = 0; s < w * h; s++) {
    if (!mask[s] || seen[s]) continue;
    let x0 = w, y0 = h, x1 = 0, y1 = 0, area = 0;
    seen[s] = 1;
    stack.push(s);
    while (stack.length) {
      const p = stack.pop()!;
      const px = p % w, py = (p / w) | 0;
      area++;
      if (px < x0) x0 = px;
      if (px > x1) x1 = px;
      if (py < y0) y0 = py;
      if (py > y1) y1 = py;
      if (px > 0 && mask[p - 1] && !seen[p - 1]) { seen[p - 1] = 1; stack.push(p - 1); }
      if (px < w - 1 && mask[p + 1] && !seen[p + 1]) { seen[p + 1] = 1; stack.push(p + 1); }
      if (py > 0 && mask[p - w] && !seen[p - w]) { seen[p - w] = 1; stack.push(p - w); }
      if (py < h - 1 && mask[p + w] && !seen[p + w]) { seen[p + w] = 1; stack.push(p + w); }
    }
    out.push({ x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1, area });
  }
  return out;
}
