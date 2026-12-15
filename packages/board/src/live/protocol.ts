import type { FrameResult } from "@pitch-engine/vision";

export type DetectorKind = "yolox-tiny" | "yolox-nano" | "simple";

export type ToWorker =
  | { type: "init"; detector: DetectorKind; tiles: number; length: number; width: number; teamAColor: string | null }
  | { type: "calibrate"; bitmap: ImageBitmap; imagePts: [number, number][]; pitchPts: [number, number][] }
  | { type: "frame"; bitmap: ImageBitmap; t: number }
  | { type: "attack"; dirA: 1 | -1 | null }
  | { type: "team-color"; color: string | null }
  | { type: "relearn" };

export type FromWorker =
  | { type: "ready"; detector: string; threads: number }
  | { type: "calibrated"; error: number; H: number[] }
  | { type: "result"; t: number; result: FrameResult; ms: number; frameW: number; frameH: number }
  | { type: "error"; message: string; during: string };
