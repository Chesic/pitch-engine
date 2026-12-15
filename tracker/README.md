# Fixed-camera tracker (v0)

Turns a match recording into moments the position board can load. **It only works when the camera doesn't move**: a tripod, fence mount or Veo-style wide camera that sees the whole pitch. Panning or zooming phone footage will confuse it. For that kind of video, use the board by hand.

## Setup (once)
```bash
cd tracker
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python track.py path/to/match.mp4 --length 55 --width 36 --a-color "#d62828" --start 600 --end 720 --out moments.json --preview preview.mp4
```
- `--length/--width`: your pitch size in meters. A good guess is fine.
- A window opens the first time. **Click the 4 pitch corners**: far-left, far-right, near-right, near-left. They're saved to `match.calib.json` and reused next time.
- `--a-color`: your team's shirt color, which makes your team "A". Leave it out and the bigger color group becomes A.
- `--start/--end`: try a 1–2 minute segment first, because a full match takes a while.
- `--every`: one snapshot per second by default. Use `0.5` for smoother playback, at the cost of bigger files.
- `--halftime 2700`: the video time in seconds when the second half starts, so attacking directions flip.
- `--preview`: writes a video with boxes (red = team A, blue = team B, grey = ignored). **Watch it** to see whether tracking worked.

Then in the board:
1. **Import JSON** → `moments.json`.
2. **Open match video…** → the **same** video file.
3. Press **play**. With **Follow video** ticked, the dots, best options and momentum playhead move with the video, blending between snapshots.
4. If something's wrong, drag it. The video pauses. Then press **Save over selected** to fix that snapshot.

If you analyzed a trimmed copy of the video, set **Offset** (seconds) so the board lines up.

## What to expect
- **Players:** good when the camera is still and players don't overlap much. Bunched players (corners, scrambles) merge into one blob.
- **Teams:** found by shirt color. Very similar kits, or a keeper whose kit matches the other team, will cause mistakes.
- **Ball:** a best-effort guess. It is often wrong, so drag it to the right place in the board.
- **Goalkeepers:** guessed as each team's deepest player near their own goal.
- Shadows, a moving camera, or spectators walking on the touchline all hurt accuracy.

## Self-test
`python tests/check_tracker.py` renders a synthetic clip with known positions and checks the tracker against it.

`python tests/make_synthetic_pan.py pan.mp4 truth.json` renders a Veo-style clip (camera pans and zooms) with the true positions and camera for every frame. It's used to test the board's Live detect; `packages/vision/scripts/probe-pan.ts` runs the live pipeline on it in Node and prints the errors.
