import type { ColoredDetection } from "@pitch-engine/vision";

export type DetectorKind = "yolox-tiny" | "yolox-nano" | "simple";

/** Page -> detect worker. Frames are in "reference" pixels (the video scaled to at most 1280 wide). */
export type ToWorker =
  | { type: "init"; detector: DetectorKind; tiles: number }
  /** After calibration: learn the grass color from this frame. */
  | { type: "calibrate"; bitmap: ImageBitmap; H: number[]; length: number; width: number }
  /** H: the camera's latest mapping, so only people on the pitch are looked for. */
  | { type: "frame"; bitmap: ImageBitmap; t: number; H: number[]; length: number; width: number };

export type FromWorker =
  | { type: "ready"; detector: string; threads: number }
  | { type: "calibrated" }
  | { type: "dets"; t: number; dets: ColoredDetection[]; ms: number; frameW: number; frameH: number }
  | { type: "error"; message: string; during: string };

/** Page -> camera worker. H is always in reference pixels; refW says how wide that is. */
export type ToCamera =
  | { type: "reset"; bitmap: ImageBitmap; H: number[]; refW: number; length: number; width: number; t: number }
  | { type: "frame"; bitmap: ImageBitmap; t: number; refW: number; jump: boolean }
  /** Latest player boxes (reference pixels), so the camera ignores moving players. */
  | { type: "players"; boxes: { x: number; y: number; w: number; h: number }[]; t: number };

export type FromCamera =
  | { type: "camera"; t: number; H: number[]; state: "ok" | "uncertain" | "lost"; lineFit: number | null; ms: number; debug?: Record<string, number | string> }
  | { type: "error"; message: string; during: string };
