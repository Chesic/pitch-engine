/**
 * Live detect: watches the video in the page, finds the players and the ball in each frame
 * and hands PitchSnapshots to the board. Also draws the calibration overlay on the video.
 */
import type { PitchSnapshot } from "@pitch-engine/engine";
import { apply, fitHomography, invert, landmarks, lineModel, LiveTracker, type ColoredDetection, type FrameResult, type Landmark, type Mat3 } from "@pitch-engine/vision";
import type { DetectorKind, FromCamera, FromWorker, ToCamera, ToWorker } from "./protocol";

export interface LiveHooks {
  /** Pitch size and team colors the board is using now. */
  pitch(): { length: number; width: number };
  /** Players per team in the board's format (5, 7, 9 or 11). */
  perTeam(): number;
  colors(): { A: string; B: string };
  teamAColor(): string | null;
  /** Called with each new snapshot while the video is analyzed. */
  onSnapshot(snap: PitchSnapshot, t: number): void;
  /** Called when live mode turns on or off. */
  onActiveChange(active: boolean): void;
}

type Phase = "off" | "loading" | "calibrating" | "running";
type CamState = "ok" | "uncertain" | "lost";

/** Detection frames: the video scaled to at most this wide ("reference" pixels). */
const MAX_FRAME_W = 1280;
/** Camera frames: small, so the camera can be followed many times a second. */
const CAM_FRAME_W = 640;
const CAM_FPS = 15;
/** How much debug history to keep (seconds of wall time). */
const DEBUG_SECONDS = 300;

const r2 = (v: number) => Math.round(v * 100) / 100;

class Rate {
  private n = 0;
  private since = performance.now();
  value = 0;
  ms = 0;
  tick(ms: number) {
    this.n++;
    this.ms = this.ms ? this.ms * 0.8 + ms * 0.2 : ms;
    const now = performance.now();
    if (now - this.since > 1000) { this.value = (this.n * 1000) / (now - this.since); this.n = 0; this.since = now; }
  }
}

export class LiveController {
  private detWorker: Worker | null = null;
  private camWorker: Worker | null = null;
  private tracker: LiveTracker | null = null;
  private phase: Phase = "off";
  private detBusy = false;
  private camBusy = false;
  /** The camera's latest mapping from reference pixels to pitch meters. */
  private H: Mat3 | null = null;
  private cam: { t: number; state: CamState; lineFit: number | null } = { t: -1, state: "ok", lineFit: null };
  /** Recent camera mappings by video time, to look up H at a detection frame's time. */
  private camHist: { t: number; H: Mat3 }[] = [];
  private pendingDets: { m: Extract<FromWorker, { type: "dets" }>; at: number } | null = null;
  private last: FrameResult | null = null;
  private clicks: { lm: Landmark; x: number; y: number }[] = [];
  private frameSize = { w: 0, h: 0 };
  private detRate = new Rate();
  private camRate = new Rate();
  private pendingInit: ((ok: boolean) => void) | null = null;
  private loopId = 0;
  private lastFrameT: number | null = null;
  private lastCamSentT = -Infinity;
  private lastDetSentT = -Infinity;
  private camJump = false;
  private detector = "";
  private debugLog = { camera: [] as Record<string, unknown>[], detections: [] as Record<string, unknown>[] };

  private readonly overlay: HTMLCanvasElement;
  private readonly g: CanvasRenderingContext2D;

  constructor(private video: HTMLVideoElement, private hooks: LiveHooks) {
    this.overlay = document.getElementById("overlay") as HTMLCanvasElement;
    this.g = this.overlay.getContext("2d")!;
    this.bindUi();
    new ResizeObserver(() => this.draw()).observe(video);
    video.addEventListener("play", () => this.startLoop());
    video.addEventListener("seeked", () => { if (this.phase === "running" && video.paused) void this.onVideoFrame(video.currentTime); });
    video.addEventListener("loadedmetadata", () => {
      if (this.phase !== "off") this.stop("New video: set up Live detect again.");
    });
  }

  get active() {
    return this.phase === "running";
  }

  // ---------- UI ----------

  private el<T extends HTMLElement>(id: string) {
    return document.getElementById(id) as T;
  }

  private bindUi() {
    this.el("live-start").addEventListener("click", () => void this.setup());
    this.el("live-stop").addEventListener("click", () => this.stop("Live detect off."));
    this.el("live-recal").addEventListener("click", () => this.beginCalibration());
    this.el("live-relearn").addEventListener("click", () => {
      this.tracker?.relearnTeams();
      this.status("Learning team colors again from the next few seconds of play.");
    });
    this.el("live-debug").addEventListener("click", () => this.saveDebugLog());
    this.el("calib-undo").addEventListener("click", () => { this.clicks.pop(); this.afterClick(); });
    this.el("calib-done").addEventListener("click", () => void this.finishCalibration());
    this.el("calib-cancel").addEventListener("click", () => {
      this.clicks = [];
      if (this.H) this.setPhase("running"); else this.stop("Calibration cancelled.");
    });
    this.el("live-detector").addEventListener("change", () => { if (this.phase !== "off") void this.init(); });
    this.el("live-tiles").addEventListener("change", () => { if (this.phase !== "off") void this.init(); });
    this.overlay.addEventListener("click", (ev) => this.onOverlayClick(ev));
  }

  private status(text: string) {
    this.el("live-status").textContent = text;
  }

  private setPhase(p: Phase) {
    const was = this.phase === "running";
    this.phase = p;
    document.body.dataset.live = p;
    this.overlay.classList.toggle("clickable", p === "calibrating");
    this.el("calib-panel").hidden = p !== "calibrating";
    this.el("live-start").hidden = p !== "off";
    this.el("live-running").hidden = p !== "running";
    if (was !== (p === "running")) this.hooks.onActiveChange(p === "running");
    this.draw();
  }

  /** Which way team A attacks (null = work it out from positions). */
  setAttack(dirA: 1 | -1 | null) {
    this.tracker?.setAttack(dirA);
  }

  setTeamAColor(color: string | null) {
    this.tracker?.setTeamAColor(color);
  }

  // ---------- Workers ----------

  private send(m: ToWorker, transfer: Transferable[] = []) {
    this.detWorker?.postMessage(m, transfer);
  }

  private sendCam(m: ToCamera, transfer: Transferable[] = []) {
    this.camWorker?.postMessage(m, transfer);
  }

  private ensureWorkers() {
    if (!this.detWorker) {
      this.detWorker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module", name: "pitch-detect" });
      this.detWorker.onmessage = (ev: MessageEvent<FromWorker>) => this.onDetMessage(ev.data);
      this.detWorker.onerror = (ev) => { this.status(`Live detect crashed: ${ev.message || "unknown error"}`); this.detBusy = false; };
    }
    if (!this.camWorker) {
      this.camWorker = new Worker(new URL("./cameraWorker.ts", import.meta.url), { type: "module", name: "pitch-camera" });
      this.camWorker.onmessage = (ev: MessageEvent<FromCamera>) => this.onCamMessage(ev.data);
      this.camWorker.onerror = (ev) => { this.status(`Camera follower crashed: ${ev.message || "unknown error"}`); this.camBusy = false; };
    }
  }

  private init(): Promise<boolean> {
    this.ensureWorkers();
    const { length, width } = this.hooks.pitch();
    if (!this.tracker || this.tracker.length !== length || this.tracker.width !== width) {
      this.tracker = new LiveTracker({ length, width, teamAColor: this.hooks.teamAColor(), perTeam: this.hooks.perTeam() });
    }
    const detector = (this.el<HTMLSelectElement>("live-detector").value as DetectorKind) || "yolox-tiny";
    const tiles = Number(this.el<HTMLSelectElement>("live-tiles").value) || 2;
    this.status(detector === "simple" ? "Starting…" : "Loading the detection model (first time: ~20 MB)…");
    return new Promise((resolve) => {
      this.pendingInit = resolve;
      this.send({ type: "init", detector, tiles });
    });
  }

  private onDetMessage(m: FromWorker) {
    switch (m.type) {
      case "ready":
        this.detector = m.detector;
        this.status(`${m.detector} ready.`);
        this.pendingInit?.(true);
        this.pendingInit = null;
        break;
      case "calibrated":
        break;
      case "error":
        this.detBusy = false;
        this.status(`Problem (${m.during}): ${m.message}`);
        if (m.during === "init") { this.pendingInit?.(false); this.pendingInit = null; }
        break;
      case "dets":
        this.detBusy = false;
        this.detRate.tick(m.ms);
        // Tell the camera where the players are, so it doesn't follow them instead of the pitch.
        this.sendCam({ type: "players", t: m.t, boxes: m.dets.filter((d) => d.cls === "person").map(({ x, y, w, h }) => ({ x, y, w, h })) });
        this.pendingDets = { m, at: performance.now() };
        this.flushDets();
        break;
    }
  }

  private onCamMessage(m: FromCamera) {
    if (m.type === "error") {
      this.camBusy = false;
      this.status(`Camera problem (${m.during}): ${m.message}`);
      return;
    }
    this.camBusy = false;
    if (this.phase !== "running" && this.phase !== "calibrating") return;
    if (m.ms) this.camRate.tick(m.ms);
    this.H = m.H;
    this.cam = { t: m.t, state: m.state, lineFit: m.lineFit };
    this.camHist.push({ t: m.t, H: m.H });
    if (this.camHist.length > 200) this.camHist.splice(0, this.camHist.length - 200);
    this.logDebug(this.debugLog.camera, { t: r2(m.t), state: m.state, fit: m.lineFit === null ? null : r2(m.lineFit), ms: Math.round(m.ms), H: m.H.map((v) => +v.toPrecision(6)), ...m.debug });
    this.flushDets();
    if (this.phase === "running") {
      this.draw();
      // Paused: once the camera has this frame, look for the players in it too.
      if (this.video.paused && this.lastDetSentT !== m.t) void this.onVideoFrame(m.t, true);
    }
  }

  /** The camera's H at video time t, from the history (null if the camera hasn't got there yet). */
  private hAt(t: number): Mat3 | null {
    const h = this.camHist;
    if (!h.length || t > h[h.length - 1]!.t + 0.02) return null;
    let i = h.length - 1;
    while (i > 0 && h[i - 1]!.t >= t) i--;
    const b = h[i]!, a = i > 0 ? h[i - 1]! : null;
    if (!a || b.t <= a.t || t >= b.t) return b.H;
    const u = (t - a.t) / (b.t - a.t);
    const na = a.H[8]!, nb = b.H[8]!;
    return a.H.map((v, k) => (v / na) * (1 - u) + (b.H[k]! / nb) * u);
  }

  /** Turn waiting detections into board positions once the camera has caught up with their frame. */
  private flushDets() {
    const p = this.pendingDets;
    if (!p || !this.tracker || this.phase !== "running") return;
    let H = this.hAt(p.m.t);
    if (!H) {
      if (performance.now() - p.at < 600) return; // camera is a little behind: wait for it
      H = this.H;
      if (!H) return;
    }
    this.pendingDets = null;
    const per = this.hooks.perTeam();
    this.tracker.setPerTeam(per);
    const res = this.tracker.update(p.m.dets as ColoredDetection[], H, p.m.t, this.cam.state, this.cam.lineFit);
    this.last = res;
    if (import.meta.env.DEV) ((window as unknown as { __liveLog?: unknown[] }).__liveLog ??= []).push({ t: p.m.t, ms: p.m.ms, H, status: res.status, snapshot: res.snapshot });
    this.logDebug(this.debugLog.detections, {
      t: r2(p.m.t), ms: Math.round(p.m.ms), boxes: p.m.dets.length, camera: this.cam.state, phase: res.status.phase,
      players: (res.snapshot?.players ?? []).map((q) => [q.id, r2(q.x), r2(q.y), q.visible ? 1 : 0, r2(q.confidence)]),
      ball: res.snapshot ? [r2(res.snapshot.ball.x), r2(res.snapshot.ball.y), r2(res.snapshot.ball.confidence ?? 1)] : null,
    });
    const s = res.status;
    const fit = s.lineFit === null ? "" : ` · line match ${Math.round(s.lineFit * 100)}%`;
    this.status(`${s.message} ${s.players} players seen · camera ${this.camRate.value.toFixed(0)} fps · players ${this.detRate.value.toFixed(1)} fps (${Math.round(this.detRate.ms)} ms)${fit}`);
    this.el("live-recal").classList.toggle("primary", s.camera === "lost");
    if (res.snapshot) this.hooks.onSnapshot(res.snapshot, p.m.t);
    this.draw();
  }

  // ---------- Debug log ----------

  private logDebug(list: Record<string, unknown>[], entry: Record<string, unknown>) {
    list.push({ at: Math.round(performance.now()), ...entry });
    const cutoff = performance.now() - DEBUG_SECONDS * 1000;
    let drop = 0;
    while (drop < list.length && (list[drop]!.at as number) < cutoff) drop++;
    if (drop > 50) list.splice(0, drop);
  }

  /** Numbers only (positions, mappings, timings): no pictures from the video. */
  private saveDebugLog() {
    const cutoff = performance.now() - DEBUG_SECONDS * 1000;
    const keep = (l: Record<string, unknown>[]) => l.filter((e) => (e.at as number) >= cutoff);
    const log = {
      kind: "pitch-engine live debug log", version: 1, saved: new Date().toISOString(),
      note: "Coordinates and timings only. H maps video pixels (scaled to frame.w x frame.h) to pitch meters.",
      detector: this.detector, frame: this.frameSize, video: { w: this.video.videoWidth, h: this.video.videoHeight },
      pitch: this.hooks.pitch(), perTeam: this.hooks.perTeam(),
      calibration: this.clicks.map((c) => ({ landmark: c.lm.id, x: r2(c.x), y: r2(c.y) })),
      camera: keep(this.debugLog.camera), detections: keep(this.debugLog.detections),
    };
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(log)], { type: "application/json" }));
    a.download = `live-debug-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    this.status(`Saved the debug log (${log.camera.length} camera updates, ${log.detections.length} detection frames).`);
  }

  // ---------- Setup and calibration ----------

  private async setup() {
    if (!this.video.src) { this.status("Open a match video first."); return; }
    this.setPhase("loading");
    if (!(await this.init())) { this.setPhase("off"); return; }
    this.beginCalibration();
  }

  private beginCalibration() {
    this.video.pause();
    this.clicks = [];
    this.fillLandmarks();
    this.setPhase("calibrating");
    this.afterClick();
  }

  stop(msg: string) {
    this.loopId++;
    this.H = null;
    this.camHist = [];
    this.pendingDets = null;
    this.last = null;
    this.clicks = [];
    this.setPhase("off");
    this.status(msg);
  }

  private fillLandmarks() {
    const { length, width } = this.hooks.pitch();
    const sel = this.el<HTMLSelectElement>("calib-landmark");
    sel.innerHTML = landmarks(length, width).map((l) => `<option value="${l.id}">${l.label}</option>`).join("");
  }

  private onOverlayClick(ev: MouseEvent) {
    if (this.phase !== "calibrating") return;
    const p = this.toFrame(ev.clientX, ev.clientY);
    if (!p) return;
    const sel = this.el<HTMLSelectElement>("calib-landmark");
    const { length, width } = this.hooks.pitch();
    const lm = landmarks(length, width).find((l) => l.id === sel.value);
    if (!lm) return;
    this.clicks = this.clicks.filter((c) => c.lm.id !== lm.id);
    this.clicks.push({ lm, x: p[0], y: p[1] });
    // Move to the next landmark not clicked yet.
    const used = new Set(this.clicks.map((c) => c.lm.id));
    const opts = [...sel.options];
    const next = opts.slice(sel.selectedIndex + 1).concat(opts).find((o) => !used.has(o.value));
    if (next) sel.value = next.value;
    this.afterClick();
  }

  /** Preview of the calibration from the clicks so far, or a reason it can't be made yet. */
  private preview(): { H: Mat3 | null; problem: string | null } {
    if (this.clicks.length < 4) return { H: null, problem: `Click ${4 - this.clicks.length} more landmark${this.clicks.length === 3 ? "" : "s"}.` };
    const pts = this.clicks.map((c) => c.lm.pos);
    // The points must not all lie on one pitch line (e.g. only the halfway line).
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    let sxx = 0, syy = 0, sxy = 0;
    for (const [x, y] of pts) { sxx += (x - mx) ** 2; syy += (y - my) ** 2; sxy += (x - mx) * (y - my); }
    const tr = (sxx + syy) / pts.length, det = (sxx * syy - sxy * sxy) / pts.length ** 2;
    const minEig = tr / 2 - Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    if (minEig < 1) return { H: null, problem: "These points are all on one line. Add one that isn't (e.g. a box corner or a corner flag)." };
    const H = fitHomography(this.clicks.map((c) => [c.x, c.y]), pts);
    if (!H.every(Number.isFinite)) return { H: null, problem: "These points don't make sense together. Undo and check them." };
    return { H, problem: null };
  }

  private afterClick() {
    const { H, problem } = this.preview();
    this.el<HTMLButtonElement>("calib-done").disabled = !H;
    this.el("calib-hint").textContent = problem ?? `${this.clicks.length} points. If the yellow lines sit on the real pitch lines, press Done. More points = better.`;
    this.draw(H);
  }

  private async finishCalibration() {
    const { H } = this.preview();
    if (!H) return;
    const ref = await this.grab();
    const small = await this.grab(CAM_FRAME_W);
    if (!ref || !small || !this.tracker) return;
    const { length, width } = this.hooks.pitch();
    const t = this.video.currentTime;
    let err = 0;
    for (const c of this.clicks) {
      const q = apply(H, c.x, c.y);
      err = Math.max(err, Math.hypot(q[0] - c.lm.pos[0], q[1] - c.lm.pos[1]));
    }
    this.H = H;
    this.cam = { t, state: "ok", lineFit: null };
    this.camHist = [{ t, H }];
    this.pendingDets = null;
    this.lastFrameT = t;
    this.lastCamSentT = t;
    this.camJump = false;
    this.camBusy = true;
    this.sendCam({ type: "reset", bitmap: small, H, refW: this.frameSize.w, length, width, t }, [small]);
    this.send({ type: "calibrate", bitmap: ref, H, length, width }, [ref]);
    this.tracker.resetTracks();
    this.setPhase("running");
    this.status(err < 1.5
      ? "Calibrated. Press play: the board follows the players. Check the yellow lines stay on the real ones."
      : `Calibrated, but your clicks disagree by up to ${err.toFixed(1)} m. If the yellow lines look off, re-calibrate.`);
    if (this.video.paused) void this.onVideoFrame(t);
  }

  // ---------- Frames ----------

  /** The frame size we analyze at (the video scaled down to at most MAX_FRAME_W wide). */
  private frameDims() {
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    const k = Math.min(1, MAX_FRAME_W / vw);
    this.frameSize = { w: Math.round(vw * k), h: Math.round(vh * k) };
    return this.frameSize;
  }

  /** The current video frame, scaled to the reference size (or to `width` wide). */
  private async grab(width?: number): Promise<ImageBitmap | null> {
    if (this.video.readyState < 2) return null;
    const { w, h } = this.frameDims();
    const k = width ? width / w : 1;
    try {
      return await createImageBitmap(this.video, { resizeWidth: Math.round(w * k), resizeHeight: Math.round(h * k), resizeQuality: "medium" });
    } catch {
      return null;
    }
  }

  /** A new video frame is showing: hand it to whichever worker is free. */
  private async onVideoFrame(t: number, detOnly = false) {
    if (this.phase !== "running") return;
    if (this.lastFrameT !== null && (t < this.lastFrameT - 0.25 || t > this.lastFrameT + 2)) {
      // A seek: old camera history no longer applies.
      this.camJump = true;
      this.camHist = [];
      this.pendingDets = null;
    }
    this.lastFrameT = t;
    const { length, width } = this.hooks.pitch();
    const camDue = this.camJump || this.video.paused || t - this.lastCamSentT >= 1 / CAM_FPS - 0.005;
    if (!detOnly && !this.camBusy && camDue) {
      this.camBusy = true;
      const jump = this.camJump;
      this.camJump = false;
      this.lastCamSentT = t;
      const bitmap = await this.grab(CAM_FRAME_W);
      if (bitmap) this.sendCam({ type: "frame", bitmap, t, refW: this.frameSize.w, jump }, [bitmap]);
      else { this.camBusy = false; this.camJump ||= jump; }
    }
    // Detection waits for the camera after a seek, so it gets the right H for gating.
    if (!this.detBusy && this.H && !this.camJump && this.camHist.length) {
      this.detBusy = true;
      this.lastDetSentT = t;
      const bitmap = await this.grab();
      if (bitmap) this.send({ type: "frame", bitmap, t, H: this.H, length, width }, [bitmap]);
      else this.detBusy = false;
    }
  }

  private startLoop() {
    const id = ++this.loopId;
    const v = this.video as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number };
    if (v.requestVideoFrameCallback) {
      const step = (_now: number, meta: { mediaTime: number }) => {
        if (id !== this.loopId) return;
        void this.onVideoFrame(meta.mediaTime);
        if (!v.paused && !v.ended) v.requestVideoFrameCallback!(step);
      };
      v.requestVideoFrameCallback(step);
      return;
    }
    const step = () => {
      if (id !== this.loopId || this.video.paused || this.video.ended) return;
      void this.onVideoFrame(this.video.currentTime);
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // ---------- Overlay ----------

  /** Where the video picture sits inside the <video> element (it is letterboxed). */
  private picture() {
    const r = this.video.getBoundingClientRect();
    const vw = this.video.videoWidth || 16, vh = this.video.videoHeight || 9;
    const k = Math.min(r.width / vw, r.height / vh);
    const w = vw * k, h = vh * k;
    return { left: r.left + (r.width - w) / 2, top: r.top + (r.height - h) / 2, w, h, rect: r };
  }

  private toFrame(clientX: number, clientY: number): [number, number] | null {
    const p = this.picture();
    const { w, h } = this.frameDims();
    const x = ((clientX - p.left) / p.w) * w, y = ((clientY - p.top) / p.h) * h;
    return x >= 0 && y >= 0 && x <= w && y <= h ? [x, y] : null;
  }

  draw(previewH?: Mat3 | null) {
    const p = this.picture();
    const parent = this.overlay.parentElement!.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const cw = Math.round(p.rect.width * dpr), ch = Math.round(p.rect.height * dpr);
    if (this.overlay.width !== cw || this.overlay.height !== ch) { this.overlay.width = cw; this.overlay.height = ch; }
    Object.assign(this.overlay.style, { left: `${p.rect.left - parent.left}px`, top: `${p.rect.top - parent.top}px`, width: `${p.rect.width}px`, height: `${p.rect.height}px` });
    const g = this.g;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.clearRect(0, 0, cw, ch);
    if (this.phase === "off" || this.phase === "loading") return;
    const fs = this.frameSize.w ? this.frameSize : this.frameDims();
    // frame pixels -> canvas pixels
    const sx = (p.w / fs.w) * dpr, sy = (p.h / fs.h) * dpr;
    const ox = (p.left - p.rect.left) * dpr, oy = (p.top - p.rect.top) * dpr;
    g.setTransform(sx, 0, 0, sy, ox, oy);
    const px = 1 / sx;

    const H = this.phase === "calibrating" ? previewH ?? this.preview().H : this.H;
    if (H) {
      const Hi = invert(H);
      const { length, width } = this.hooks.pitch();
      // Sign of the projective scale for points in front of the camera (the pitch center is).
      const sign = Math.sign(Hi[6]! * length / 2 + Hi[7]! * width / 2 + Hi[8]!) || 1;
      g.strokeStyle = "rgba(255, 224, 102, 0.85)";
      g.lineWidth = 2 * px;
      for (const line of lineModel(length, width)) {
        g.beginPath();
        let started = false;
        // Subdivide so lines behind the camera don't wrap around.
        for (let i = 0; i < line.length - 1; i++) {
          const [x0, y0] = line[i]!, [x1, y1] = line[i + 1]!;
          for (let k = 0; k <= 8; k++) {
            const u = k / 8;
            const q = projectSafe(Hi, x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, sign);
            if (!q) { started = false; continue; }
            if (!started) { g.moveTo(q[0], q[1]); started = true; } else g.lineTo(q[0], q[1]);
          }
        }
        g.stroke();
      }
    }

    if (this.phase === "calibrating") {
      g.font = `${13 * px}px system-ui, sans-serif`;
      for (const c of this.clicks) {
        g.fillStyle = "#ff3b30";
        g.beginPath(); g.arc(c.x, c.y, 5 * px, 0, Math.PI * 2); g.fill();
        g.strokeStyle = "#fff"; g.lineWidth = 1.5 * px; g.stroke();
        g.fillStyle = "#fff";
        g.fillText(c.lm.label.replace(/^.*?: /, ""), c.x + 8 * px, c.y - 6 * px);
      }
      return;
    }

    if (this.last) {
      const colors = this.hooks.colors();
      for (const b of this.last.boxes) {
        g.lineWidth = 2 * px;
        g.strokeStyle = b.cls === "ball" ? "#ffffff" : b.team ? colors[b.team] : "rgba(200,200,200,0.7)";
        g.strokeRect(b.x, b.y, b.w, b.h);
      }
    }
  }
}

function projectSafe(Hi: Mat3, x: number, y: number, sign: number): [number, number] | null {
  const w = (Hi[6]! * x + Hi[7]! * y + Hi[8]!) * sign;
  if (w <= 1e-9) return null; // behind the camera
  const q = apply(Hi, x, y);
  return Number.isFinite(q[0]) && Number.isFinite(q[1]) ? [q[0], q[1]] : null;
}
