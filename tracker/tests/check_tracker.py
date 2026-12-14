#!/usr/bin/env python3
"""
End-to-end check: render a synthetic clip, run track.py on it, compare to ground truth.
Run: python tracker/tests/check_tracker.py
"""
import json
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.join(HERE, "..", "track.py")


def main():
    tmp = tempfile.mkdtemp()
    video, truth_path, out = (os.path.join(tmp, n) for n in ("clip.mp4", "truth.json", "moments.json"))
    subprocess.run([sys.executable, os.path.join(HERE, "make_synthetic.py"), video, truth_path], check=True)
    truth = json.load(open(truth_path))
    corners = ";".join(f"{x},{y}" for x, y in truth["corners"])
    subprocess.run(
        [sys.executable, TRACK, video, "--length", str(truth["length"]), "--width", str(truth["width"]),
         "--corners", corners, "--calib", os.path.join(tmp, "c.json"), "--every", "1", "--a-color", "#c82828", "--out", out],
        check=True,
    )
    snaps = json.load(open(out))
    assert len(snaps) >= 10, f"expected >= 10 snapshots, got {len(snaps)}"

    errors, team_ok, team_n, counts = [], 0, 0, []
    for s in snaps:
        frame = min(truth["frames"], key=lambda f: abs(f["t"] - s["t"]))
        visible = [p for p in s["players"] if p["visible"]]
        counts.append(len(visible))
        for p in visible:
            nearest = min(frame["players"], key=lambda q: math.hypot(q["x"] - p["x"], q["y"] - p["y"]))
            errors.append(math.hypot(nearest["x"] - p["x"], nearest["y"] - p["y"]))
            team_n += 1
            team_ok += nearest["team"] == p["team"]
        assert s["attack"]["A"] == 1, "team A (red) starts on the left so should attack right"

    errors.sort()
    median = errors[len(errors) // 2]
    p90 = errors[int(len(errors) * 0.9)]
    acc = team_ok / team_n
    avg_count = sum(counts) / len(counts)
    print(f"snapshots={len(snaps)} players/snapshot={avg_count:.1f} (truth 14) "
          f"position error median={median:.2f} m p90={p90:.2f} m team accuracy={acc:.1%}")
    assert median < 1.5, "positions too far off"
    assert acc > 0.9, "team split too inaccurate"
    assert avg_count > 9, "too many players missed"
    print("OK")


if __name__ == "__main__":
    main()
