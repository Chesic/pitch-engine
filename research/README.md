# Research workbench (Python)

Not shipped in the extension. It's used to:
1. Load open tracking and event data with `kloppy` and convert it to PitchSnapshot JSON (`spec/snapshot.md`).
2. Fit an expected-threat (xT/EPV) grid to replace the placeholder in `packages/engine/src/value.ts`, exported as `models/xt_grid.json`.
3. Backtest: check that momentum peaks come before real shots and goals, and compare against VAEP (`socceraction`).

Keep downloaded data in `research/data/` (git-ignored) and record every source in `DATA_LICENSES.md` before use.
