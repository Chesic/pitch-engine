# pitch-engine (working name)

An open-source "chess engine" for soccer. Give it a snapshot of where the players and ball are, and it tells you:

- **Momentum**: each team's threat over time, as a line graph.
- **Active players**: who is actually involved in the play right now.
- **Best options** for the player on the ball, ranked, each with its chance of success, its upside and its counterattack risk.
- **Risk slider**: from "protect the lead" to "need a goal".

It needs **no prior knowledge** of the teams or the match. Anything that can produce a [PitchSnapshot](spec/snapshot.md) can be analyzed: open tracking datasets, your own camera footage, and later, live video in a Chrome extension.

> Status: engine core, a position board that finds the players in your video as it plays (fixed camera or a following camera like Veo), and an offline fixed-camera tracker. See [the roadmap](#roadmap).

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

Other commands: `pnpm test` (all tests), `pnpm demo` (prints sample analyses).

### Analyze your own match
**Option 1, automatic (Live detect):**
1. Run `pnpm board` and open http://localhost:5173. Set the format (5/7/9/11-a-side), the pitch size and your team's shirt color.
2. **Open match video…**: the file plays in the page and is never uploaded.
3. Under **Live detect**, press **Start live detect…**. Pause on a frame where pitch markings show. Pick a landmark from the list (a corner, a penalty-box corner, the halfway line, the center circle…) and click exactly where it is on the video. Do this for **4 or more** spread-out points. When the yellow lines sit on the real lines, press **Done**.
4. Press **play**. The board follows the players and the ball, learns the two teams' shirt colors in the first few seconds, and records a moment every second, which builds the momentum graph.
5. If the yellow lines drift off the real ones, or after a replay or camera cut, press **Re-calibrate**. If players land in the wrong team, press **Relearn team colors** or set your team's color. **Swap directions** sets who attacks which way.
6. Player numbers on the board are **slots** for each team (1 up to the players per team of the format you picked), not shirt numbers. A player who leaves the view keeps their slot and stays, faded, where they were last seen.
7. If something looks wrong (lines sliding off, players in odd places), press **Save debug log** and share the file. It holds positions, camera mappings and timings from the last 5 minutes, never pictures from the video.
8. Drag anything it got wrong: the video pauses, and **Save over selected** or **+ Add moment** keeps your fix.

The camera is followed in its own background worker many times a second, separately from the slower player detection; while it's unsure, positions are held rather than guessed.

Detectors: **AI: accurate** (YOLOX-tiny, best for real footage), **AI: fast** (YOLOX-nano), **Simple (no AI)** (color blobs: quick, but merges players who overlap). **Detail** cuts the frame into tiles so distant players are big enough to find: higher is better for wide shots like Veo, but slower.

Honest limits of this first version: far-away and bunched-up players get missed or merged; players off-screen stay where they were last seen, faded; a slower laptop may look for players only 2–4 times per second (the video keeps playing at normal speed; the camera itself is still followed several times a second). It has been tested on synthetic follow-cam footage, not yet on many real matches, so please report how it does on yours.

**Option 2, by hand (any footage):** pause on a moment, drag the dots to where players are, **double-click** whoever has the ball, then **+ Add moment**. Repeat every few seconds through an attack.

**Option 3, offline tracker (fixed camera):** see [tracker/README.md](tracker/README.md). Run the tracker on your video, **Import JSON** in the board, open the same video and press **play**. With **Follow video** on, the board moves along with the recorded moments.

**Export CSV/JSON** to keep your work (it is also auto-saved in the browser). Note that Export → Import JSON only saves and restores the board; it doesn't analyze the video.

## How it works

| Step | File | Method |
|---|---|---|
| Who wins the ball where | `packages/engine/src/pitchControl.ts` | Physics-based pitch control (Spearman 2018): time to intercept plus a probabilistic contest. No training data. |
| Who matters right now | `activePlayers.ts` | Players who can reach the ball within about 4 s, pass targets, and their markers. Only these get full calculations. |
| What each spot is worth | `value.ts` | **Placeholder** hand-tuned surface based on goal angle. To be replaced by a fitted expected-threat grid. |
| Candidate moves | `options.ts` | Passes to active teammates, passes into space, 8 dribble directions, a shot. |
| Ranking | `options.ts` | `score = P(success)·value − λ·P(fail)·counterDanger`, where λ comes from the risk slider (4 → 1 → 0). |
| Finding players in video | `packages/vision` | YOLOX detector (ONNX Runtime Web) in a Web Worker, shirt-color teams (k-means), camera calibration from clicked landmarks, camera motion by optical flow with drift correction against the painted lines. |
| Momentum | `momentum.ts` | Exponential moving average of per-team threat (10 s window) plus a confidence value for shading. |

## Roadmap
0. ✅ Monorepo, snapshot spec, license ledger
1. ✅ Engine core with tests (heuristic value surface)
2. ✅ Position board: tag your own match by hand, momentum graph, CSV/JSON export, follows video playback (`packages/board`)
3. ✅ Fixed-camera tracker v0: background subtraction, shirt-color teams, manual pitch calibration (`tracker/`)
4. Research: fit the value grid and backtest against open tracking data (`research/`)
5. ✅ Live detect in the board: YOLOX detector, moving (follow-cam) cameras, landmark calibration (`packages/vision`)
6. Better tracking: automatic calibration, re-identifying players after they leave the view, jersey numbers
7. Chrome extension: the same engine and overlay on top of web video

## Legal notes
- Analysis runs **locally**. The tool never stores or redistributes video, only derived coordinates.
- It does **not** bypass DRM. Protected streams (most paid sports services) can't be captured, by design.
- No league, tournament or federation names or logos in the product branding.
- Every dataset and model used is recorded in [DATA_LICENSES.md](DATA_LICENSES.md). This is not legal advice.

## License
Code: Apache-2.0. Data and model weights: see DATA_LICENSES.md.
