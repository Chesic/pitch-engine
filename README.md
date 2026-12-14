# pitch-engine (working name)

An open-source "chess engine" for soccer. Give it a snapshot of where the players and ball are, and it tells you:

- **Momentum**: each team's threat over time, as a line graph.
- **Active players**: who is actually involved in the play right now.
- **Best options** for the player on the ball, ranked, each with its chance of success, its upside and its counterattack risk.
- **Risk slider**: from "protect the lead" to "need a goal".

It needs **no prior knowledge** of the teams or the match. Anything that can produce a [PitchSnapshot](spec/snapshot.md) can be analyzed: open tracking datasets, your own camera footage, and later, live video in a Chrome extension.

> Status: **Phase 1, engine core.** Data replay, the Chrome extension and video tracking come next. See [the roadmap](#roadmap).

## Try it

```bash
pnpm install
pnpm test   # engine unit tests
pnpm demo   # prints sample analyses and a momentum run
```

## How it works

| Step | File | Method |
|---|---|---|
| Who wins the ball where | `packages/engine/src/pitchControl.ts` | Physics-based pitch control (Spearman 2018): time to intercept plus a probabilistic contest. No training data. |
| Who matters right now | `activePlayers.ts` | Players who can reach the ball within about 4 s, pass targets, and their markers. Only these get full calculations. |
| What each spot is worth | `value.ts` | **Placeholder** hand-tuned surface based on goal angle. To be replaced by a fitted expected-threat grid. |
| Candidate moves | `options.ts` | Passes to active teammates, passes into space, 8 dribble directions, a shot. |
| Ranking | `options.ts` | `score = P(success)·value − λ·P(fail)·counterDanger`, where λ comes from the risk slider (4 → 1 → 0). |
| Momentum | `momentum.ts` | Exponential moving average of per-team threat (10 s window) plus a confidence value for shading. |

## Roadmap
0. ✅ Monorepo, snapshot spec, license ledger
1. ✅ Engine core with tests (heuristic value surface)
2. Research: fit the value grid and backtest against open tracking data (`research/`)
3. Chrome extension replay mode: overlay, momentum graph, report, driven by an open dataset
4. Live video: tab capture → player detection → team split by jersey color → pitch calibration → tracking → snapshots
5. Polish: confidence display, report export, performance

## Legal notes
- Analysis runs **locally**. The tool never stores or redistributes video, only derived coordinates.
- It does **not** bypass DRM. Protected streams (most paid sports services) can't be captured, by design.
- No league, tournament or federation names or logos in the product branding.
- Every dataset and model used is recorded in [DATA_LICENSES.md](DATA_LICENSES.md). This is not legal advice.

## License
Code: Apache-2.0. Data and model weights: see DATA_LICENSES.md.
