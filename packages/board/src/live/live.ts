/**
 * Live detect: watches the video in the page, finds the players and the ball in each frame
 * and hands PitchSnapshots to the board. Also draws the calibration overlay on the video.
 */
import type { PitchSnapshot } from "@pitch-engine/engine";
import { apply, fitHomography, invert, landmarks, lineModel, type FrameResult, type Landmark, type Mat3 } from "@pitch-engine/vision";
import type { DetectorKind, FromWorker, ToWorker } from "./protocol";

export interface LiveHooks {
  /** Pitch size and team colors the board is using now. */
  pitch(): { length: number; width: number };
  colors(): { A: string; B: string };
  teamAColor(): string | null;
  /** Called with each new snapshot while the video is analyzed. */
  onSnapshot(snap: PitchSnapshot, t: number): void;
  /** Called when live mode turns on or off. */
  onActiveChange(active: boolean): void;
}

type Phase = "off" | "loading" | "calibrating" | "running";

const MAX_FRAME_W = 1280;

export class LiveController {
  private worker: Worker | null = null;
  private phase: Phase = "off";
  private busy = false;
  private H: Mat3 | null = null;
  private last: { result: FrameResult; frameW: number; frameH: number } | null = null;
  private clicks: { lm: Landmark; x: number; y: number }[] = [];
  private frameSize = { w: 0, h: 0 };
  private fps = { n: 0, since: performance.now(), value: 0, ms: 0 };
  private pendingInit: ((ok: boolean) => void) | null = null;
  private loopId = 0;
  private wantFrame = false;

  private readonly overlay: HTMLCanvasElement;
  private readonly g: CanvasRenderingContext2D;

  constructor(private video: HTMLVideoElement, private hooks: LiveHooks) {
    this.overlay = document.getElementById("overlay") as HTMLCanvasElement;
    this.g = this.overlay.getContext("2d")!;
    this.bindUi();
    new ResizeObserver(() => this.draw()).observe(video);
    video.addEventListener("play", () => this.startLoop());
    video.addEventListener("seeked", () => { if (this.phase === "running" && video.paused) this.requestFrame(); });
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
      this.send({ type: "relearn" });
      this.status("Learning team colors again from the next few seconds of play.");
    });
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

  /** Tells the worker which way team A attacks (null = work it out from positions). */
  setAttack(dirA: 1 | -1 | null) {
    this.send({ type: "attack", dirA });
  }

  setTeamAColor(color: string | null) {
    this.send({ type: "team-color", color });
  }

  // ---------- Worker ----------

  private send(m: ToWorker, transfer: Transferable[] = []) {
    this.worker?.postMessage(m, transfer);
  }

  private ensureWorker() {
    if (this.worker) return;
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<FromWorker>) => this.onMessage(ev.data);
    this.worker.onerror = (ev) => {
      this.status(`Live detect crashed: ${ev.message || "unknown error"}`);
      this.busy = false;
    };
  }

  private init(): Promise<boolean> {
    this.ensureWorker();
    const { length, width } = this.hooks.pitch();
    const detector = (this.el<HTMLSelectElement>("live-detector").value as DetectorKind) || "yolox-tiny";
    const tiles = Number(this.el<HTMLSelectElement>("live-tiles").value) || 2;
    this.status(detector === "simple" ? "Starting…" : "Loading the detection model (first time: ~20 MB)…");
    return new Promise((resolve) => {
      this.pendingInit = resolve;
      this.send({ type: "init", detector, tiles, length, width, teamAColor: this.hooks.teamAColor() });
    });
  }

  private onMessage(m: FromWorker) {
    switch (m.type) {
      case "ready":
        this.status(`${m.detector} ready.`);
        this.pendingInit?.(true);
        this.pendingInit = null;
        break;
      case "error":
        this.busy = false;
        this.status(`Problem (${m.during}): ${m.message}`);
        if (m.during === "init") { this.pendingInit?.(false); this.pendingInit = null; }
        break;
      case "calibrated":
        this.H = m.H;
        this.setPhase("running");
        this.status(m.error < 1.5
          ? "Calibrated. Press play: the board follows the players. Check the yellow lines stay on the real ones."
          : `Calibrated, but your clicks disagree by up to ${m.error.toFixed(1)} m. If the yellow lines look off, re-calibrate.`);
        if (this.video.paused) this.requestFrame();
        break;
      case "result": {
        this.busy = false;
        this.last = { result: m.result, frameW: m.frameW, frameH: m.frameH };
        if (import.meta.env.DEV) ((window as unknown as { __liveLog?: unknown[] }).__liveLog ??= []).push({ t: m.t, ms: m.ms, H: m.result.H, status: m.result.status, snapshot: m.result.snapshot });
        if (m.result.H) this.H = m.result.H;
        this.fps.n++;
        this.fps.ms = this.fps.ms ? this.fps.ms * 0.8 + m.ms * 0.2 : m.ms;
        const now = performance.now();
        if (now - this.fps.since > 1000) {
          this.fps.value = (this.fps.n * 1000) / (now - this.fps.since);
          this.fps.n = 0; this.fps.since = now;
        }
        if (this.phase !== "running") break;
        const s = m.result.status;
        const fit = s.lineFit === null ? "" : ` · line match ${Math.round(s.lineFit * 100)}%`;
        this.status(`${s.message} ${s.players} players seen · ${this.fps.value.toFixed(1)} analyzed fps (${Math.round(this.fps.ms)} ms each)${fit}`);
        this.el("live-recal").classList.toggle("primary", s.camera === "lost");
        if (m.result.snapshot) this.hooks.onSnapshot(m.result.snapshot, m.t);
        this.draw();
        if (this.wantFrame) { this.wantFrame = false; this.requestFrame(); }
        break;
      }
    }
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
    cancelAnimationFrame(this.loopId);
    this.H = null;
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
    const bitmap = await this.grab();
    if (!bitmap) return;
    this.send({
      type: "calibrate",
      bitmap,
      imagePts: this.clicks.map((c) => [c.x, c.y]),
      pitchPts: this.clicks.map((c) => [c.lm.pos[0], c.lm.pos[1]]),
    }, [bitmap]);
  }

  // ---------- Frames ----------

  /** The frame size we analyze at (the video scaled down to at most MAX_FRAME_W wide). */
  private frameDims() {
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    const k = Math.min(1, MAX_FRAME_W / vw);
    this.frameSize = { w: Math.round(vw * k), h: Math.round(vh * k) };
    return this.frameSize;
  }

  private async grab(): Promise<ImageBitmap | null> {
    if (this.video.readyState < 2) return null;
    const { w, h } = this.frameDims();
    try {
      return await createImageBitmap(this.video, { resizeWidth: w, resizeHeight: h, resizeQuality: "medium" });
    } catch {
      return null;
    }
  }

  private async requestFrame() {
    if (this.phase !== "running") return;
    if (this.busy) { this.wantFrame = true; return; }
    this.busy = true;
    const t = this.video.currentTime;
    const bitmap = await this.grab();
    if (!bitmap) { this.busy = false; return; }
    this.send({ type: "frame", bitmap, t }, [bitmap]);
  }

  private startLoop() {
    cancelAnimationFrame(this.loopId);
    const step = () => {
      if (this.video.paused || this.video.ended) return;
      if (this.phase === "running" && !this.busy) void this.requestFrame();
      this.loopId = requestAnimationFrame(step);
    };
    this.loopId = requestAnimationFrame(step);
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
      for (const b of this.last.result.boxes) {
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
