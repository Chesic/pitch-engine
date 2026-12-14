/** Run: pnpm demo. Analyzes a sample position at three risk settings and prints a short momentum run. */
import { analyze, MomentumTracker } from "../src/index.js";
import { buildUpScene, counterAttackScene } from "../test/fixtures.js";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const snap = counterAttackScene();

function show(title: string, s: ReturnType<typeof counterAttackScene>, appetite: number) {
  const t0 = performance.now();
  const a = analyze(s, { riskAppetite: appetite });
  const ms = (performance.now() - t0).toFixed(1);
  console.log(`\n=== ${title} — ${ms} ms ===`);
  console.log(`Carrier ${a.carrier?.id}, team ${a.possessingTeam} controls ball ${pct(a.ballControl)}`);
  console.log(`Active players (${a.active.length}/${s.players.length}): ${a.active.map((p) => `${p.id}[${p.reason}]`).join(" ")}`);
  for (const [i, o] of a.options.entries()) {
    const what = o.kind === "pass" ? `pass to ${o.receiverId}` : `${o.kind} → (${o.target.x.toFixed(0)}, ${o.target.y.toFixed(0)})`;
    console.log(
      `  ${i + 1}. ${what.padEnd(26)} success ${pct(o.pSuccess).padStart(6)}  value ${pct(o.valueIfSuccess).padStart(6)}  counter-risk ${pct(o.risk).padStart(5)}  EV ${pct(o.expectedValue)}`,
    );
  }
}

show("Attack: team A near the box (balanced)", snap, 0.5);
const build = buildUpScene();
for (const [label, appetite] of [["Protect the lead", 0], ["Balanced", 0.5], ["Need a goal", 1]] as const) {
  show(`Build-up under a press — ${label} (risk appetite ${appetite})`, build, appetite);
}

// Momentum: team A's attack builds, then team B wins the ball and counters.
console.log("\n=== Momentum (net > 0 means team A on top) ===");
const m = new MomentumTracker(10);
for (let t = 0; t <= 40; t += 2) {
  const s = structuredClone(snap);
  s.t = t;
  if (t >= 20) {
    // B wins it and breaks into A's half (B attacks towards x = 0).
    const bx = 50 - (t - 20) * 1.5;
    s.ball = { x: bx, y: 34, owner: "b5" };
    s.players.find((p) => p.id === "b5")!.x = bx;
    s.players.find((p) => p.id === "b5")!.y = 34;
  }
  const a = analyze(s);
  const pt = m.push(t, a.threat, a.confidence);
  const bar = "█".repeat(Math.round(Math.abs(pt.net) * 200));
  console.log(`t=${String(t).padStart(2)}s ${pt.net >= 0 ? "A" : "B"} ${bar}`);
}
