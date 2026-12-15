import {
  analyze,
  MomentumTracker,
  pitchControlGrid,
  snapshotAt,
  withParams,
  type Analysis,
  type PitchSnapshot,
  type PlayerState,
  type TeamId,
} from "@pitch-engine/engine";
import { LiveController } from "./live/live";

// ---------- State ----------

type Status = "ok" | "unsure" | "off";
interface Moment { t: number; snap: PitchSnapshot }
interface Session {
  version: 1;
  format: number;
  names: Record<TeamId, string>;
  colors: Record<TeamId, string>;
  appetite: number;
  snap: PitchSnapshot;
  status: Record<string, Status>;
  moments: Moment[];
}

const PITCH_SIZES: Record<number, [number, number]> = { 11: [105, 68], 9: [72, 45], 7: [55, 36], 5: [40, 25] };
// Fractions of the pitch for a team attacking to the right: [xFrac, yFrac], goalkeeper first.
const FORMATIONS: Record<number, [number, number][]> = {
  11: [[0.04, 0.5], [0.2, 0.15], [0.18, 0.38], [0.18, 0.62], [0.2, 0.85], [0.33, 0.15], [0.31, 0.38], [0.31, 0.62], [0.33, 0.85], [0.45, 0.4], [0.45, 0.6]],
  9: [[0.04, 0.5], [0.2, 0.25], [0.18, 0.5], [0.2, 0.75], [0.33, 0.2], [0.31, 0.5], [0.33, 0.8], [0.45, 0.38], [0.45, 0.62]],
  7: [[0.05, 0.5], [0.2, 0.3], [0.2, 0.7], [0.33, 0.2], [0.31, 0.5], [0.33, 0.8], [0.45, 0.5]],
  5: [[0.06, 0.5], [0.22, 0.3], [0.22, 0.7], [0.4, 0.35], [0.4, 0.65]],
};
const RANK_COLORS = ["#2ecc71", "#f1c40f", "#e67e22"];
const STORAGE_KEY = "pitch-engine-board-v1";

function freshSnapshot(format: number, length: number, width: number): PitchSnapshot {
  const players: PlayerState[] = [];
  for (const team of ["A", "B"] as TeamId[]) {
    FORMATIONS[format]!.forEach(([fx, fy], i) => {
      const x = team === "A" ? fx * length : (1 - fx) * length;
      players.push({ id: `${team}${i + 1}`, team, x, y: fy * width, vx: 0, vy: 0, visible: true, confidence: 1, isGoalkeeper: i === 0 });
    });
  }
  const striker = players.filter((p) => p.team === "A").at(-1)!;
  return {
    t: 0,
    pitch: { length, width },
    attack: { A: 1, B: -1 },
    ball: { x: striker.x + 1, y: striker.y, owner: striker.id },
    players,
    source: "board",
  };
}

function defaultSession(): Session {
  const [l, w] = PITCH_SIZES[11]!;
  return { version: 1, format: 11, names: { A: "My team", B: "Opponent" }, colors: { A: "#e63946", B: "#3a86ff" }, appetite: 0.5, snap: freshSnapshot(11, l, w), status: {}, moments: [] };
}

let S: Session = defaultSession();
let selectedMoment: number | null = null;
let showHeat = false;
let heatCache: string | null = null;
let last: Analysis | null = null;
/** Analysis per moment, so long matches don't re-analyze thousands of moments on every render. */
let analysisCache = new WeakMap<Moment, Analysis>();
/** True after the user edits the board while following the video; playback resumes following. */
let editing = false;

// ---------- Auto-save (IndexedDB: a full match of tracker data is too big for localStorage) ----------

let dbPromise: Promise<IDBDatabase> | null = null;
function db(): Promise<IDBDatabase> {
  dbPromise ??= new Promise((resolve, reject) => {
    const req = indexedDB.open("pitch-engine", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("kv");
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
  return dbPromise;
}
async function idbGet<T>(key: string): Promise<T | undefined> {
  const d = await db();
  return new Promise((resolve, reject) => {
    const req = d.transaction("kv").objectStore("kv").get(key);
    req.onsuccess = () => resolve(req.result as T | undefined);
    req.onerror = () => reject(req.error);
  });
}
async function idbSet(key: string, value: unknown): Promise<void> {
  const d = await db();
  return new Promise((resolve, reject) => {
    const tx = d.transaction("kv", "readwrite");
    tx.objectStore("kv").put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

/** Loads the saved session (or one saved by older versions in localStorage). */
async function loadSession(): Promise<Session | null> {
  try {
    const stored = await idbGet<Session>(STORAGE_KEY);
    if (stored) return { ...defaultSession(), ...stored };
  } catch { /* IndexedDB unavailable: fall through */ }
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      localStorage.removeItem(STORAGE_KEY);
      return { ...defaultSession(), ...JSON.parse(raw) };
    }
  } catch { /* ignore broken storage */ }
  return null;
}

let saveTimer = 0;
/** Saves the session shortly after the last change (cheap to call often). */
function save() {
  clearTimeout(saveTimer);
  saveTimer = window.setTimeout(() => {
    idbSet(STORAGE_KEY, S).catch((e) => console.warn("Could not auto-save the session:", e));
  }, 400);
}

// ---------- Helpers ----------

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
const fmtTime = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, "0")}`;
function parseTime(s: string): number {
  const parts = s.trim().split(":").map(Number);
  if (parts.some((n) => Number.isNaN(n))) return 0;
  return parts.reduce((acc, n) => acc * 60 + n, 0);
}
const clone = <T,>(v: T): T => structuredClone(v);

/** The snapshot the engine sees: off-pitch players removed, unsure ones down-weighted. */
function engineSnapshot(snap: PitchSnapshot, status: Record<string, Status>): PitchSnapshot {
  const players = snap.players
    .filter((p) => status[p.id] !== "off")
    .map((p) => {
      const st = status[p.id];
      // No status set: keep the input's own confidence (e.g. from the video tracker).
      if (st === "unsure") return { ...p, confidence: Math.min(p.confidence, 0.4), visible: false };
      if (st === "ok") return { ...p, confidence: 1, visible: true };
      return p;
    });
  const owner = snap.ball.owner && players.some((p) => p.id === snap.ball.owner) ? snap.ball.owner : null;
  return { ...snap, players, ball: { ...snap.ball, owner } };
}

function label(p: PlayerState) {
  return p.id.slice(1);
}

function describeOption(o: Analysis["options"][number]): string {
  if (o.kind === "pass") return `Pass to #${o.receiverId!.slice(1)}`;
  if (o.kind === "pass_space") return "Pass into space";
  if (o.kind === "carry") return "Dribble";
  return "Shoot";
}

// ---------- Pitch rendering ----------

const svg = $("pitch") as unknown as SVGSVGElement;

function markings(L: number, W: number): string {
  const s = Math.min(1, L / 105); // shrink boxes on small pitches
  const boxD = 16.5 * s, boxW = Math.min(40.32 * s, W * 0.7), sixD = 5.5 * s, sixW = Math.min(18.32 * s, W * 0.4);
  const goalW = Math.min(7.32, W * 0.25), circle = 9.15 * s;
  const line = `stroke="rgba(255,255,255,.75)" stroke-width="0.3" fill="none"`;
  return `
    <rect x="0" y="0" width="${L}" height="${W}" ${line}/>
    <line x1="${L / 2}" y1="0" x2="${L / 2}" y2="${W}" ${line}/>
    <circle cx="${L / 2}" cy="${W / 2}" r="${circle}" ${line}/>
    <circle cx="${L / 2}" cy="${W / 2}" r="0.4" fill="rgba(255,255,255,.75)"/>
    <rect x="0" y="${(W - boxW) / 2}" width="${boxD}" height="${boxW}" ${line}/>
    <rect x="${L - boxD}" y="${(W - boxW) / 2}" width="${boxD}" height="${boxW}" ${line}/>
    <rect x="0" y="${(W - sixW) / 2}" width="${sixD}" height="${sixW}" ${line}/>
    <rect x="${L - sixD}" y="${(W - sixW) / 2}" width="${sixD}" height="${sixW}" ${line}/>
    <rect x="-1.5" y="${(W - goalW) / 2}" width="1.5" height="${goalW}" ${line}/>
    <rect x="${L}" y="${(W - goalW) / 2}" width="1.5" height="${goalW}" ${line}/>`;
}

function heatLayer(snap: PitchSnapshot): string {
  if (!showHeat) return "";
  if (heatCache) return heatCache;
  const cell = Math.max(1, snap.pitch.length / 50);
  const g = pitchControlGrid(snap, "A", withParams(), cell);
  let out = "";
  for (let r = 0; r < g.rows; r++) {
    for (let c = 0; c < g.cols; c++) {
      const v = g.values[r * g.cols + c]!; // control for A
      const color = v >= 0.5 ? S.colors.A : S.colors.B;
      const a = Math.abs(v - 0.5) * 0.9;
      out += `<rect x="${c * cell}" y="${r * cell}" width="${cell + 0.05}" height="${cell + 0.05}" fill="${color}" fill-opacity="${a.toFixed(2)}"/>`;
    }
  }
  heatCache = `<g>${out}</g>`;
  return heatCache;
}

function arrow(x1: number, y1: number, x2: number, y2: number, color: string, width: number, dashed = false): string {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const h = 1.6 + width;
  const hx1 = x2 - h * Math.cos(ang - 0.4), hy1 = y2 - h * Math.sin(ang - 0.4);
  const hx2 = x2 - h * Math.cos(ang + 0.4), hy2 = y2 - h * Math.sin(ang + 0.4);
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}" stroke-linecap="round" ${dashed ? 'stroke-dasharray="1.2 1"' : ""}/>
    <polygon points="${x2},${y2} ${hx1},${hy1} ${hx2},${hy2}" fill="${color}"/>`;
}

function renderPitch() {
  const { length: L, width: W } = S.snap.pitch;
  svg.setAttribute("viewBox", `-3 -3 ${L + 6} ${W + 6}`);
  const es = engineSnapshot(S.snap, S.status);
  last = analyze(es, { riskAppetite: S.appetite, topN: 3 });
  const active = new Set(last.active.map((a) => a.id));

  let options = "";
  last.options.forEach((o, i) => {
    const color = RANK_COLORS[i]!;
    options += arrow(S.snap.ball.x, S.snap.ball.y, o.target.x, o.target.y, color, i === 0 ? 0.7 : 0.45, o.kind === "carry");
    options += `<circle cx="${o.target.x}" cy="${o.target.y}" r="1.4" fill="${color}"/><text x="${o.target.x}" y="${o.target.y + 0.55}" font-size="1.6" text-anchor="middle" font-weight="700" fill="#000">${i + 1}</text>`;
  });

  const k = Math.max(0.6, Math.min(1, L / 105)); // smaller dots on small pitches
  let players = "";
  for (const p of S.snap.players) {
    const st: Status = S.status[p.id] ?? (p.confidence < 0.7 ? "unsure" : "ok");
    const color = S.colors[p.team];
    const isActive = active.has(p.id) && st !== "off";
    players += `<g class="player" data-id="${p.id}" opacity="${st === "off" ? 0.25 : 1}">
      ${isActive ? `<circle cx="${p.x}" cy="${p.y}" r="${2.6 * k}" fill="none" stroke="#ffe066" stroke-width="${0.35 * k}"/>` : ""}
      <circle cx="${p.x}" cy="${p.y}" r="${1.7 * k}" fill="${st === "unsure" ? "transparent" : color}" stroke="${st === "unsure" ? color : "#fff"}" stroke-width="${st === "unsure" ? 0.5 : 0.25}" ${st === "unsure" ? 'stroke-dasharray="0.8 0.5"' : ""}/>
      ${p.isGoalkeeper ? `<circle cx="${p.x}" cy="${p.y}" r="${1.1 * k}" fill="none" stroke="#fff" stroke-width="0.2"/>` : ""}
      <text x="${p.x}" y="${p.y + 0.6 * k}" font-size="${1.7 * k}" text-anchor="middle" fill="${st === "unsure" ? color : "#fff"}" font-weight="700" pointer-events="none">${label(p)}</text>
    </g>`;
  }
  const b = S.snap.ball;
  const ball = `<g class="ball" data-id="ball"><circle cx="${b.x}" cy="${b.y}" r="${0.9 * k}" fill="#fff" stroke="#000" stroke-width="${0.25 * k}"/></g>`;

  svg.innerHTML = `<rect x="-3" y="-3" width="${L + 6}" height="${W + 6}" fill="#2f6b3a"/>
    ${heatLayer(es)}${markings(L, W)}${options}${players}${ball}`;
  renderAnalysis();
}

function renderAnalysis() {
  const a = last!;
  const team = a.possessingTeam;
  const carrier = a.carrier ? `${esc(S.names[a.carrier.team])} #${label(a.carrier)}` : "Loose ball";
  let html = `<div class="stat"><span>On the ball</span><b>${carrier}</b></div>
    <div class="stat"><span>${team ? esc(S.names[team]) : "–"} control of ball</span><b>${pct(a.ballControl)}</b></div>
    <div class="stat"><span>Threat ${esc(S.names.A)} / ${esc(S.names.B)}</span><b>${pct(a.threat.A)} / ${pct(a.threat.B)}</b></div>
    <div class="stat"><span>Active players</span><b>${a.active.length} of ${engineSnapshot(S.snap, S.status).players.length}</b></div>
    <div class="stat"><span>Confidence</span><b>${pct(a.confidence)}</b></div>`;
  if (a.options.length) {
    html += `<table><thead><tr><th>#</th><th>Option</th><th class="num" title="Chance it works">Works</th><th class="num" title="Value of the new position (for a shot: goal)">Value</th><th class="num" title="Expected counterattack danger if it fails">Risk</th></tr></thead><tbody>`;
    a.options.forEach((o, i) => {
      html += `<tr><td><span class="rank" style="background:${RANK_COLORS[i]}">${i + 1}</span></td><td>${esc(describeOption(o))}</td>
        <td class="num">${pct(o.pSuccess)}</td><td class="num">${pct(o.valueIfSuccess)}</td><td class="num">${pct(o.risk)}</td></tr>`;
    });
    html += `</tbody></table>`;
  } else {
    html += `<p class="hint">Nobody is within 3 m of the ball. Double-click a player to give them the ball.</p>`;
  }
  $("analysis").innerHTML = html;
}

// ---------- Dragging ----------

let dragId: string | null = null;
let dragStart: { x: number; y: number } | null = null;
function svgPoint(ev: PointerEvent) {
  const pt = new DOMPoint(ev.clientX, ev.clientY).matrixTransform(svg.getScreenCTM()!.inverse());
  const { length: L, width: W } = S.snap.pitch;
  return { x: Math.max(-2, Math.min(L + 2, pt.x)), y: Math.max(-2, Math.min(W + 2, pt.y)) };
}
svg.addEventListener("pointerdown", (ev) => {
  if (ev.button !== 0) return;
  const el = (ev.target as Element).closest("[data-id]");
  if (!el) return;
  dragId = el.getAttribute("data-id");
  dragStart = { x: ev.clientX, y: ev.clientY };
  startEditing();
});
svg.addEventListener("pointermove", (ev) => {
  if (!dragId) return;
  if (dragStart) {
    // Only capture once the pointer really moves, so double-clicks still reach the player.
    if (Math.hypot(ev.clientX - dragStart.x, ev.clientY - dragStart.y) < 3) return;
    dragStart = null;
    svg.setPointerCapture(ev.pointerId);
  }
  const { x, y } = svgPoint(ev);
  heatCache = null;
  if (dragId === "ball") {
    S.snap.ball = { ...S.snap.ball, x, y, owner: null };
  } else {
    const p = S.snap.players.find((q) => q.id === dragId)!;
    const dx = x - p.x, dy = y - p.y;
    p.x = x; p.y = y;
    if (S.snap.ball.owner === p.id) { S.snap.ball.x += dx; S.snap.ball.y += dy; }
  }
  if (!showHeat) renderPitch();
  else requestAnimationFrame(renderPitch);
});
svg.addEventListener("pointerup", (ev) => {
  const moved = dragId && !dragStart;
  dragId = null;
  dragStart = null;
  if (svg.hasPointerCapture(ev.pointerId)) svg.releasePointerCapture(ev.pointerId);
  if (moved) { save(); renderPitch(); }
});
svg.addEventListener("dblclick", (ev) => {
  const id = (ev.target as Element).closest("[data-id]")?.getAttribute("data-id");
  const p = S.snap.players.find((q) => q.id === id);
  if (!p) return;
  startEditing();
  const dir = S.snap.attack[p.team];
  S.snap.ball = { x: p.x + dir * 2.4, y: p.y, owner: p.id };
  S.status[p.id] = "ok";
  heatCache = null; save(); renderPitch();
});
svg.addEventListener("contextmenu", (ev) => {
  const id = (ev.target as Element).closest("[data-id]")?.getAttribute("data-id");
  if (!id || id === "ball") return;
  ev.preventDefault();
  startEditing();
  const next: Record<Status, Status> = { ok: "unsure", unsure: "off", off: "ok" };
  S.status[id] = next[S.status[id] ?? "ok"];
  heatCache = null; save(); renderPitch();
});

// ---------- Moments & momentum ----------

/** Seconds to add to a moment's time to get the video time (for trimmed or offset videos). */
function videoOffset(): number {
  return Number(($("offset") as HTMLInputElement).value) || 0;
}

/** Current time in "moment time" (video time minus the offset). */
function currentTime(): number {
  const v = $("video") as HTMLVideoElement;
  return v.src ? v.currentTime - videoOffset() : parseTime(($("time") as HTMLInputElement).value);
}

function sortMoments() {
  const sel = selectedMoment === null ? null : S.moments[selectedMoment];
  S.moments.sort((a, b) => a.t - b.t);
  selectedMoment = sel ? S.moments.indexOf(sel) : null;
}

function momentAnalysis(m: Moment): Analysis {
  let a = analysisCache.get(m);
  if (!a) {
    a = analyze(m.snap, { riskAppetite: S.appetite, topN: 1 });
    analysisCache.set(m, a);
  }
  return a;
}

/** Puts a snapshot on the board for viewing and editing. */
function loadSnapshotIntoEditor(snap: PitchSnapshot) {
  S.snap = clone(snap);
  S.status = {};
  if (snap.source === "board") {
    // Board moments store unsure players with confidence 0.4 and drop off-pitch ones.
    const present = new Set(snap.players.map((p) => p.id));
    for (const p of snap.players) if (p.confidence < 1) S.status[p.id] = "unsure";
    for (const p of freshSnapshot(S.format, snap.pitch.length, snap.pitch.width).players) {
      if (!present.has(p.id)) { S.snap.players.push(p); S.status[p.id] = "off"; }
    }
  }
}

function momentSnap(): PitchSnapshot {
  const s = engineSnapshot(S.snap, S.status);
  return { ...clone(s), t: currentTime() };
}

/** Moments (kept sorted by time) with their cached analysis and the momentum line. */
function analyzeMoments() {
  const tracker = new MomentumTracker(withParams().momentumWindow);
  return S.moments.map((m, i) => {
    const a = momentAnalysis(m);
    return { i, m, a, pt: tracker.push(m.t, a.threat, a.confidence) };
  });
}

/** Maps a moment time to x on the momentum chart (null while the chart is empty). */
let chartX: ((t: number) => number) | null = null;

function renderMoments() {
  const rows = analyzeMoments();
  $("moment-count").textContent = `${S.moments.length} moment${S.moments.length === 1 ? "" : "s"}`;
  ($("save-moment") as HTMLButtonElement).disabled = selectedMoment === null;

  const list = $("moment-list");
  list.innerHTML = rows.map(({ i, m, a }) => {
    const best = a.options[0];
    const who = a.carrier ? `${esc(S.names[a.carrier.team])} #${label(a.carrier)}` : "Loose ball";
    return `<li data-i="${i}" class="${i === selectedMoment ? "sel" : ""}"><span class="t">${fmtTime(m.t)}</span>
      <span class="desc">${who}${best ? ` → ${esc(describeOption(best))} (${pct(best.pSuccess)})` : ""}</span>
      <button class="btn sm" data-del="${i}" title="Delete">✕</button></li>`;
  }).join("");

  // Momentum chart: net (A − B), shaded band for low confidence.
  const chart = $("momentum") as unknown as SVGSVGElement;
  const Wd = 600, H = 140, pad = 24;
  chart.setAttribute("viewBox", `0 0 ${Wd} ${H}`);
  if (rows.length < 2) {
    chartX = null;
    chart.innerHTML = `<text x="${Wd / 2}" y="${H / 2}" fill="#8b98a5" font-size="13" text-anchor="middle">Add 2+ moments to see the momentum graph</text>`;
    return;
  }
  const t0 = rows[0]!.m.t, t1 = rows.at(-1)!.m.t || t0 + 1;
  const band = (c: number) => (1 - c) * 0.05;
  const maxV = Math.max(0.02, ...rows.map((r) => Math.abs(r.pt.net) + band(r.pt.confidence)));
  const X = (t: number) => pad + ((t - t0) / Math.max(1e-6, t1 - t0)) * (Wd - pad * 2);
  chartX = (t: number) => Math.max(pad, Math.min(Wd - pad, X(t)));
  const Y = (v: number) => H / 2 - (v / maxV) * (H / 2 - 12);
  const line = rows.map((r) => `${X(r.m.t)},${Y(r.pt.net)}`).join(" ");
  const upper = rows.map((r) => `${X(r.m.t)},${Y(r.pt.net + band(r.pt.confidence))}`);
  const lower = rows.map((r) => `${X(r.m.t)},${Y(r.pt.net - band(r.pt.confidence))}`).reverse();
  const areaA = `${X(t0)},${Y(0)} ${line} ${X(t1)},${Y(0)}`;
  chart.innerHTML = `
    <defs><clipPath id="top"><rect x="0" y="0" width="${Wd}" height="${Y(0)}"/></clipPath><clipPath id="bot"><rect x="0" y="${Y(0)}" width="${Wd}" height="${H}"/></clipPath></defs>
    <polygon points="${areaA}" fill="${S.colors.A}" fill-opacity=".45" clip-path="url(#top)"/>
    <polygon points="${areaA}" fill="${S.colors.B}" fill-opacity=".45" clip-path="url(#bot)"/>
    <polygon points="${[...upper, ...lower].join(" ")}" fill="#fff" fill-opacity=".08"/>
    <line x1="${pad}" y1="${Y(0)}" x2="${Wd - pad}" y2="${Y(0)}" stroke="#8b98a5" stroke-width="1"/>
    <polyline points="${line}" fill="none" stroke="#fff" stroke-width="1.5"/>
    ${rows.length <= 400 ? rows.map((r) => `<circle cx="${X(r.m.t)}" cy="${Y(r.pt.net)}" r="2.5" fill="#fff"/>`).join("") : ""}
    <line id="playhead" x1="0" y1="4" x2="0" y2="${H - 16}" stroke="#ffe066" stroke-width="1.5" visibility="hidden"/>
    <text x="4" y="14" fill="${S.colors.A}" font-size="11">${esc(S.names.A)} ▲</text>
    <text x="4" y="${H - 4}" fill="${S.colors.B}" font-size="11">${esc(S.names.B)} ▼</text>
    <text x="${pad}" y="${H - 4}" fill="#8b98a5" font-size="10" text-anchor="start" dx="60">${fmtTime(t0)}</text>
    <text x="${Wd - pad}" y="${H - 4}" fill="#8b98a5" font-size="10" text-anchor="end">${fmtTime(t1)}</text>`;
  if (selectedMoment !== null && S.moments[selectedMoment]) setPlayhead(S.moments[selectedMoment]!.t);
}

function setPlayhead(t: number | null) {
  const line = document.getElementById("playhead");
  if (!line || !chartX) return;
  if (t === null) { line.setAttribute("visibility", "hidden"); return; }
  const x = String(chartX(t));
  line.setAttribute("x1", x);
  line.setAttribute("x2", x);
  line.setAttribute("visibility", "visible");
}

/** Marks moment i as selected without rebuilding the list (cheap enough to run during playback). */
function highlightMoment(i: number | null) {
  selectedMoment = i;
  const list = $("moment-list");
  list.querySelector("li.sel")?.classList.remove("sel");
  ($("save-moment") as HTMLButtonElement).disabled = i === null;
  if (i === null) return;
  const li = list.children[i] as HTMLElement | undefined;
  if (!li) return;
  li.classList.add("sel");
  if (li.offsetTop < list.scrollTop || li.offsetTop + li.offsetHeight > list.scrollTop + list.clientHeight) {
    list.scrollTop = li.offsetTop - list.clientHeight / 2;
  }
}

$("moment-list").addEventListener("click", (ev) => {
  const target = ev.target as HTMLElement;
  const del = target.closest("[data-del]")?.getAttribute("data-del");
  if (del !== undefined && del !== null) {
    ev.stopPropagation();
    S.moments.splice(Number(del), 1);
    selectedMoment = null;
    save(); renderMoments();
    return;
  }
  const li = target.closest("li");
  if (!li) return;
  const i = Number(li.getAttribute("data-i"));
  const m = S.moments[i]!;
  loadSnapshotIntoEditor(m.snap);
  highlightMoment(i);
  setPlayhead(m.t);
  const v = $("video") as HTMLVideoElement;
  if (v.src) { v.pause(); v.currentTime = m.t + videoOffset(); }
  ($("time") as HTMLInputElement).value = fmtTime(m.t);
  heatCache = null; syncControls(); renderPitch();
});

$("add-moment").addEventListener("click", () => {
  const m = { t: currentTime(), snap: momentSnap() };
  S.moments.push(m);
  selectedMoment = S.moments.length - 1;
  sortMoments();
  save(); renderMoments();
});
$("save-moment").addEventListener("click", () => {
  if (selectedMoment === null) return;
  // Keep the moment's own time: you are correcting what happened at that moment.
  const t = S.moments[selectedMoment]!.t;
  S.moments[selectedMoment] = { t, snap: { ...momentSnap(), t } };
  editing = false;
  save(); renderMoments(); setFollowStatus("Saved. Press play to keep following.");
});

// ---------- Controls ----------

function syncControls() {
  ($("format") as HTMLSelectElement).value = String(S.format);
  ($("pitch-len") as HTMLInputElement).value = String(S.snap.pitch.length);
  ($("pitch-wid") as HTMLInputElement).value = String(S.snap.pitch.width);
  ($("risk") as HTMLInputElement).value = String(S.appetite);
  for (const t of ["A", "B"] as TeamId[]) {
    ($(`name-${t}`) as HTMLInputElement).value = S.names[t];
    ($(`color-${t}`) as HTMLInputElement).value = S.colors[t];
    $(`dir-${t}`).textContent = S.snap.attack[t] === 1 ? "attacks →" : "← attacks";
  }
  const a = S.appetite;
  $("risk-label").textContent = a < 0.2 ? "Protect the lead" : a < 0.4 ? "Careful" : a <= 0.6 ? "Balanced" : a <= 0.8 ? "Positive" : "Need a goal";
}

function resetPositions(format = S.format) {
  const L = Number(($("pitch-len") as HTMLInputElement).value) || PITCH_SIZES[format]![0];
  const W = Number(($("pitch-wid") as HTMLInputElement).value) || PITCH_SIZES[format]![1];
  const attack = S.snap.attack;
  S.snap = freshSnapshot(format, L, W);
  if (attack.A === -1) flip();
  S.status = {};
  heatCache = null;
}

function flip() {
  const L = S.snap.pitch.length;
  S.snap.attack = { A: S.snap.attack.B, B: S.snap.attack.A };
  for (const p of S.snap.players) { p.x = L - p.x; }
  S.snap.ball.x = L - S.snap.ball.x;
  heatCache = null;
}

$("format").addEventListener("change", (ev) => {
  S.format = Number((ev.target as HTMLSelectElement).value);
  const [l, w] = PITCH_SIZES[S.format]!;
  ($("pitch-len") as HTMLInputElement).value = String(l);
  ($("pitch-wid") as HTMLInputElement).value = String(w);
  resetPositions(); save(); syncControls(); renderPitch();
});
for (const id of ["pitch-len", "pitch-wid"]) {
  $(id).addEventListener("change", () => {
    const L = Number(($("pitch-len") as HTMLInputElement).value);
    const W = Number(($("pitch-wid") as HTMLInputElement).value);
    if (!(L >= 20 && W >= 15)) return;
    const sx = L / S.snap.pitch.length, sy = W / S.snap.pitch.width;
    for (const p of S.snap.players) { p.x *= sx; p.y *= sy; }
    S.snap.ball.x *= sx; S.snap.ball.y *= sy;
    S.snap.pitch = { length: L, width: W };
    heatCache = null; save(); renderPitch();
  });
}
$("flip").addEventListener("click", () => {
  if (live.active) {
    // Live positions are real positions: only change who attacks which way.
    S.snap.attack = { A: S.snap.attack.B, B: S.snap.attack.A };
    live.setAttack(S.snap.attack.A);
    heatCache = null;
  } else flip();
  save(); syncControls(); renderPitch();
});
$("reset").addEventListener("click", () => { resetPositions(); save(); syncControls(); renderPitch(); });
$("heat").addEventListener("change", (ev) => { showHeat = (ev.target as HTMLInputElement).checked; heatCache = null; renderPitch(); });
$("risk").addEventListener("input", (ev) => {
  S.appetite = Number((ev.target as HTMLInputElement).value);
  analysisCache = new WeakMap();
  save(); syncControls(); renderPitch(); renderMoments();
});
for (const t of ["A", "B"] as TeamId[]) {
  $(`name-${t}`).addEventListener("input", (ev) => { S.names[t] = (ev.target as HTMLInputElement).value || t; save(); renderAnalysis(); renderMoments(); });
  $(`color-${t}`).addEventListener("input", (ev) => { S.colors[t] = (ev.target as HTMLInputElement).value; heatCache = null; save(); renderPitch(); renderMoments(); });
  $(`color-${t}`).addEventListener("change", () => { if (t === "A") live.setTeamAColor(S.colors.A); });
}

// Video
const video = $("video") as HTMLVideoElement;
$("video-file").addEventListener("change", (ev) => {
  const f = (ev.target as HTMLInputElement).files?.[0];
  if (!f) return;
  if (video.src) URL.revokeObjectURL(video.src);
  video.src = URL.createObjectURL(f);
  $("video-hint").textContent = `${f.name} — moments use the video's current time.`;
  setFollowStatus(S.moments.length ? "Press play: the board will follow the video." : "Add moments (or import the tracker's file) to follow the video.");
});
video.addEventListener("loadeddata", () => followUpdate());
video.addEventListener("timeupdate", () => {
  ($("time") as HTMLInputElement).value = fmtTime(video.currentTime);
  if (video.paused) followUpdate();
});

// ---------- Follow video ----------
// Moves the board along with the video, blending between the moments around the current time.

const followBox = $("follow") as HTMLInputElement;
let lastHeatAt = 0;
let rafId = 0;

function setFollowStatus(text: string) {
  $("follow-status").textContent = text;
}

function following(): boolean {
  return followBox.checked && !!video.src && S.moments.length > 0 && !editing && !live.active;
}

function followUpdate() {
  if (!following()) return;
  const t = video.currentTime - videoOffset();
  const r = snapshotAt(S.moments, t);
  setPlayhead(t);
  if (r.mode === "none" || !r.snap) {
    setFollowStatus("No moments near this time in the video.");
    return;
  }
  loadSnapshotIntoEditor(r.snap);
  if (showHeat) {
    const now = performance.now();
    if (video.paused || now - lastHeatAt > 500) { heatCache = null; lastHeatAt = now; }
  } else heatCache = null;
  renderPitch();
  if (r.index !== selectedMoment) highlightMoment(r.index);
  setFollowStatus(r.mode === "interpolated" ? "Following the video (blending between moments)." : "Following the video (nearest moment; no moments close by).");
}

function startEditing() {
  if (!live.active && (!followBox.checked || !video.src || S.moments.length === 0)) return;
  if (!video.paused) video.pause();
  editing = true;
  setFollowStatus(live.active
    ? "Paused to edit. Add moment / Save over selected keeps your fix; press play to go back to live detect."
    : "Paused to edit. Use Save over selected to keep changes, or press play to continue.");
}

function tick() {
  followUpdate();
  if (!video.paused && !video.ended) rafId = requestAnimationFrame(tick);
}
video.addEventListener("play", () => {
  editing = false;
  cancelAnimationFrame(rafId);
  rafId = requestAnimationFrame(tick);
});
video.addEventListener("pause", () => { cancelAnimationFrame(rafId); save(); });
video.addEventListener("seeking", () => { editing = false; });
video.addEventListener("seeked", followUpdate);
followBox.addEventListener("change", () => {
  editing = false;
  if (followBox.checked) followUpdate();
  else setFollowStatus("Not following the video.");
});
$("offset").addEventListener("change", followUpdate);
document.querySelectorAll<HTMLButtonElement>("[data-step]").forEach((b) =>
  b.addEventListener("click", () => { if (video.src) { video.pause(); video.currentTime = Math.max(0, video.currentTime + Number(b.dataset.step)); } }),
);

// ---------- Live detect ----------
// Finds the players in the video itself while it plays, and records a moment each second.

let lastRecorded = -1;
let lastLiveRender = 0;
const live = new LiveController(video, {
  pitch: () => S.snap.pitch,
  perTeam: () => S.format,
  colors: () => S.colors,
  teamAColor: () => S.colors.A,
  onActiveChange(active) {
    editing = false;
    lastRecorded = -1;
    setFollowStatus(active ? "Live detect is on (Follow video is paused while it runs)." : followBox.checked ? "Follow video is back on." : "");
  },
  onSnapshot(snap, videoT) {
    if (editing) return;
    const t = videoT - videoOffset();
    loadSnapshotIntoEditor({ ...snap, t });
    const now = performance.now();
    if (showHeat && now - lastHeatAt > 500) { heatCache = null; lastHeatAt = now; } else if (!showHeat) heatCache = null;
    if (now - lastLiveRender > 30 || video.paused) { renderPitch(); lastLiveRender = now; }
    syncControls();
    setPlayhead(t);
    const sec = Math.floor(t);
    if (($("live-record") as HTMLInputElement).checked && sec !== lastRecorded && !video.paused) {
      lastRecorded = sec;
      // Replace what was recorded around this time before (e.g. when re-watching a part).
      S.moments = S.moments.filter((m) => Math.abs(m.t - t) >= 0.5);
      S.moments.push({ t, snap: { ...momentSnap(), t } });
      selectedMoment = null;
      sortMoments();
      save(); renderMoments(); setPlayhead(t);
    }
  },
});

// Import / export
function download(name: string, text: string, type: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("export-json").addEventListener("click", () => download("pitch-engine-session.json", JSON.stringify(S, null, 1), "application/json"));
$("export-csv").addEventListener("click", () => {
  const head = ["time_s", "time", "team_on_ball", "carrier", "best_option", "works", "value", "risk", `threat_${S.names.A}`, `threat_${S.names.B}`, "momentum_net", "confidence"];
  const lines = analyzeMoments().map(({ m, a, pt }) => {
    const o = a.options[0];
    return [m.t.toFixed(2), fmtTime(m.t), a.possessingTeam ? S.names[a.possessingTeam] : "", a.carrier ? `#${label(a.carrier)}` : "",
      o ? describeOption(o) : "", o?.pSuccess.toFixed(3) ?? "", o?.valueIfSuccess.toFixed(3) ?? "", o?.risk.toFixed(3) ?? "",
      a.threat.A.toFixed(4), a.threat.B.toFixed(4), pt.net.toFixed(4), a.confidence.toFixed(2)]
      .map((v) => `"${String(v).replace(/"/g, '""')}"`).join(",");
  });
  download("pitch-engine-moments.csv", [head.join(","), ...lines].join("\n"), "text/csv");
});
$("import").addEventListener("change", async (ev) => {
  const f = (ev.target as HTMLInputElement).files?.[0];
  if (!f) return;
  try {
    const data = JSON.parse(await f.text());
    if (Array.isArray(data)) {
      // A plain list of PitchSnapshots, e.g. from the video tracker.
      S.moments = data.map((s: PitchSnapshot) => ({ t: s.t, snap: s }));
      if (data[0]) { S.snap = clone(data[0]); S.status = {}; }
    } else if (data.version === 1 && data.snap) {
      S = { ...defaultSession(), ...data };
    } else if (Array.isArray(data.snapshots)) {
      S.moments = data.snapshots.map((s: PitchSnapshot) => ({ t: s.t, snap: s }));
      if (data.snapshots[0]) { S.snap = clone(data.snapshots[0]); S.status = {}; }
    } else throw new Error("Unrecognized file");
    const snaps = [S.snap, ...S.moments.map((m) => m.snap)];
    // Typical (upper-quartile) number of visible players per team, robust to tracker glitches.
    const counts = snaps.flatMap((sn) => (["A", "B"] as TeamId[]).map((t) => sn.players.filter((p) => p.team === t && p.visible).length)).sort((a, b) => a - b);
    const perTeam = counts[Math.floor(counts.length * 0.75)] ?? 11;
    S.format = [5, 7, 9, 11].find((f) => f >= perTeam) ?? 11;
    selectedMoment = null;
    sortMoments();
    analysisCache = new WeakMap();
    heatCache = null; save(); syncControls(); renderPitch(); renderMoments();
    setFollowStatus(video.src ? "Press play: the board will follow the video." : "Now open the same match video and press play.");
  } catch (e) {
    alert(`Could not import: ${(e as Error).message}`);
  }
  (ev.target as HTMLInputElement).value = "";
});

const help = $("help") as HTMLDialogElement;
$("help-btn").addEventListener("click", () => help.showModal());

syncControls();
renderPitch();
renderMoments();

loadSession().then((stored) => {
  if (stored) {
    S = stored;
    sortMoments();
    syncControls();
    renderPitch();
    renderMoments();
  } else {
    help.showModal();
    save();
  }
});
