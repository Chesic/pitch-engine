# pitch-engine (working name)

An open-source "chess engine" for soccer. Give it a snapshot of where the players and ball are, and it tells you:

- **Momentum**: each team's threat over time, as a line graph.
- **Active players**: who is actually involved in the play right now.
- **Best options** for the player on the ball, ranked, each with its chance of success, its upside and its counterattack risk.
- **Risk slider**: from "protect the lead" to "need a goal".

It needs **no prior knowledge** of the teams or the match. Anything that can produce a [PitchSnapshot](spec/snapshot.md) can be analyzed: open tracking datasets, your own camera footage, and later, live video in a Chrome extension.

> Status: engine core, a position board, and a first fixed-camera video tracker. See [the roadmap](#roadmap).

## Run it on your computer

You need [Node.js 22.12 or newer](https://nodejs.org) (the "LTS" download; check with `node -v`) and pnpm (`npm install -g pnpm`). For the video tracker you also need [Python 3.10+](https://www.python.org).

```bash
git clone https://github.com/Chesic/pitch-engine.git
cd pitch-engine     # git clone makes this folder: run every command from inside it
pnpm install
pnpm board          # opens the position board at http://localhost:5173
```

> Getting `ERR_PNPM_RECURSIVE_RUN_FIRST_FAIL` or an "Unsupported engine" message? Your Node.js is too old: install the current LTS from nodejs.org, open a **new** terminal, check `node -v`, then run `pnpm install` again.
>
> Getting `ERR_PNPM_NO_PKG_MANIFEST` / "No package.json found"? You're one folder too high. Run `cd pitch-engine`, check that `ls` (or `dir` on Windows) lists `package.json`, then run `pnpm install` again.

Other commands: `pnpm test` (engine tests), `pnpm demo` (prints sample analyses).

### Analyze your own match
**Option 1, by hand (any footage):**
1. Run `pnpm board` and open http://localhost:5173.
2. **Open match video…**: the file plays in the page and is never uploaded.
3. Set the format (5/7/9/11-a-side), the pitch size and your team color.
4. Pause on a moment. Drag the dots to where players are. **Double-click** whoever has the ball.
5. Read the top 3 options and move the **risk slider**. Press **+ Add moment**.
6. Repeat every few seconds through an attack to build the momentum graph. **Export CSV/JSON** to keep it.

**Option 2, automatic (fixed camera only):** see [tracker/README.md](tracker/README.md). Run the tracker on your video, **Import JSON** in the board, open the same video and press **play**. With **Follow video** on, the board moves along with the match. Drag anything it got wrong, then press **Save over selected**.

> The board does not watch the video itself yet. It follows *moments*: ones you placed by hand, or ones from the tracker. Tracking a camera that pans (Veo follow-cam, a phone) is on the roadmap.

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
2. ✅ Position board: tag your own match by hand, momentum graph, CSV/JSON export, follows video playback (`packages/board`)
3. ✅ Fixed-camera tracker v0: background subtraction, shirt-color teams, manual pitch calibration (`tracker/`)
4. Research: fit the value grid and backtest against open tracking data (`research/`)
5. Better tracking: a licensed person/ball detector, moving cameras, automatic pitch calibration
6. Chrome extension: the same engine and overlay on top of web video

## Legal notes
- Analysis runs **locally**. The tool never stores or redistributes video, only derived coordinates.
- It does **not** bypass DRM. Protected streams (most paid sports services) can't be captured, by design.
- No league, tournament or federation names or logos in the product branding.
- Every dataset and model used is recorded in [DATA_LICENSES.md](DATA_LICENSES.md). This is not legal advice.

## License
Code: Apache-2.0. Data and model weights: see DATA_LICENSES.md.
