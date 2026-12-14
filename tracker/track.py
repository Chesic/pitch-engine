#!/usr/bin/env python3
"""
Fixed-camera match tracker (v0).

Turns a recording from a camera that does NOT move (tripod, fence mount,
Veo-style wide camera) into PitchSnapshot JSON that the position board can
import (Import JSON). Everything runs locally; no video leaves your computer.

How it works:
  1. Calibration: you click the 4 pitch corners once. That gives a homography
     (image pixels -> pitch meters).
  2. Detection: background subtraction finds moving people; the bottom-center
     of each box is where their feet touch the pitch.
  3. Teams: shirt colors are clustered (k-means); the two biggest groups are the
     teams, anything else (referee, keepers in odd kits) is ignored.
  4. Tracking: detections are linked frame to frame. When someone disappears
     their position is predicted and their confidence fades.
  5. Ball: a best-effort guess (small bright blob). Check and fix it in the board.

Usage:
  python track.py match.mp4 --length 55 --width 36 --out moments.json
  python track.py match.mp4 --start 600 --end 660 --every 1 --preview preview.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

# ---------------------------------------------------------------- calibration

CORNER_NAMES = [
    "far-LEFT corner",
    "far-RIGHT corner",
    "near-RIGHT corner",
    "near-LEFT corner",
]


def pitch_corners(length: float, width: float) -> list[list[float]]:
    # x along the length (left -> right on screen), y from far sideline (0) to near sideline (width)
    return [[0, 0], [length, 0], [length, width], [0, width]]


def click_corners(frame: np.ndarray) -> list[list[float]]:
    """Ask the user to click the 4 pitch corners in a window."""
    pts: list[list[float]] = []
    win = "Click the 4 pitch corners (Backspace = undo, Enter = done, Esc = quit)"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([float(x), float(y)])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        img = frame.copy()
        for i, (x, y) in enumerate(pts):
            cv2.circle(img, (int(x), int(y)), 7, (0, 255, 255), -1)
            cv2.putText(img, str(i + 1), (int(x) + 9, int(y) - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        msg = f"Click {len(pts) + 1}/4: the {CORNER_NAMES[len(pts)]}" if len(pts) < 4 else "Press Enter to confirm"
        cv2.putText(img, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(img, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.imshow(win, img)
        k = cv2.waitKey(30) & 0xFF
        if k in (8, 127) and pts:
            pts.pop()
        elif k in (13, 10) and len(pts) == 4:
            break
        elif k == 27:
            sys.exit("Calibration cancelled.")
    cv2.destroyWindow(win)
    return pts


def get_homography(args, frame: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
    world = pitch_corners(args.length, args.width)
    if args.corners:
        img = [[float(v) for v in p.split(",")] for p in args.corners.split(";")]
    elif args.calib and os.path.exists(args.calib):
        with open(args.calib) as f:
            data = json.load(f)
        img = [p["image"] for p in data["points"]]
        world = [p["pitch"] for p in data["points"]]
    else:
        print("No calibration yet: a window will open. Click the 4 corners of the pitch.")
        img = click_corners(frame)
    if len(img) < 4:
        sys.exit("Need at least 4 calibration points.")
    H, _ = cv2.findHomography(np.float32(img), np.float32(world))
    if H is None:
        sys.exit("Calibration failed: are the points in the right order?")
    if args.calib and not os.path.exists(args.calib):
        with open(args.calib, "w") as f:
            json.dump({"points": [{"image": i, "pitch": w} for i, w in zip(img, world)]}, f, indent=1)
        print(f"Saved calibration to {args.calib} (reused next time).")
    return H, img


def to_pitch(H: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    if not pts:
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), H).reshape(-1, 2)


# ---------------------------------------------------------------- detection

@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x, y, w, h in pixels
    foot_px: tuple[float, float]
    pos: tuple[float, float] = (0.0, 0.0)  # pitch meters
    color: np.ndarray | None = None  # Lab shirt color
    team: str | None = None


class Detector:
    def __init__(self, frame_shape, pitch_mask: np.ndarray, min_area: float | None):
        h, w = frame_shape[:2]
        self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=36, detectShadows=True)
        self.min_area = min_area or h * w * 0.00012
        self.pitch_mask = pitch_mask
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (player mask, raw mask). The raw mask keeps small blobs like the ball intact."""
        raw = self.bg.apply(frame)
        raw[raw == 127] = 0  # drop shadows
        mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.dilate(mask, self.kernel, iterations=2)
        return mask, raw

    def _inside(self, fx: float, fy: float) -> bool:
        m = self.pitch_mask
        return m[min(max(int(fy), 0), m.shape[0] - 1), min(max(int(fx), 0), m.shape[1] - 1)] > 0

    def detect(self, frame: np.ndarray, masks: tuple[np.ndarray, np.ndarray]):
        mask, raw = masks
        players: list[Detection] = []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            fx, fy = x + w / 2, y + h
            if self._inside(fx, fy) and cv2.contourArea(c) >= self.min_area and h >= 0.8 * w:
                players.append(Detection(box=(x, y, w, h), foot_px=(fx, fy)))

        # Ball candidates: small, roundish, bright, low-saturation blobs that are not part of a player.
        balls: list[tuple[float, float, float]] = []  # x_px, y_px, score
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        boxes = [d.box for d in players]
        contours, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if not (3 <= area < self.min_area * 0.6 and 0.5 < w / max(h, 1) < 2.0 and max(w, h) <= 25):
                continue
            cx, cy = x + w / 2, y + h / 2
            if not self._inside(cx, cy):
                continue
            if any(bx - 2 <= cx <= bx + bw + 2 and by - 2 <= cy <= by + bh + 2 for bx, by, bw, bh in boxes):
                continue
            roi = hsv[y : y + h, x : x + w]
            score = float(np.max(roi[..., 2])) - 0.5 * float(np.mean(roi[..., 1]))
            balls.append((cx, cy, score))
        return players, balls


def shirt_color(frame: np.ndarray, det: Detection, grass_lab: np.ndarray) -> np.ndarray | None:
    x, y, w, h = det.box
    crop = frame[y + int(h * 0.15) : y + int(h * 0.5), x + int(w * 0.2) : x + max(int(w * 0.8), int(w * 0.2) + 1)]
    if crop.size == 0:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    keep = np.linalg.norm(lab - grass_lab, axis=1) > 25  # ignore grass pixels in the box
    if keep.sum() < 4:
        return None
    return np.median(lab[keep], axis=0)


def hex_to_lab(hexcolor: str) -> np.ndarray:
    h = hexcolor.lstrip("#")
    bgr = np.uint8([[[int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)]]])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)


class TeamClassifier:
    """k-means on shirt colors. The two biggest clusters are the teams."""

    def __init__(self, samples: list[np.ndarray], a_color: str | None):
        data = np.float32(samples)
        k = 3 if len(data) >= 30 else 2
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, labels, centers = cv2.kmeans(data, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        sizes = np.bincount(labels.ravel(), minlength=k)
        order = np.argsort(-sizes)
        team_centers = [centers[order[0]], centers[order[1]]]
        if a_color is not None:
            target = hex_to_lab(a_color)
            if np.linalg.norm(team_centers[1] - target) < np.linalg.norm(team_centers[0] - target):
                team_centers.reverse()
        self.centers = {"A": team_centers[0], "B": team_centers[1]}
        self.others = [centers[i] for i in order[2:]]
        print(
            "Teams found (Lab colors): "
            + ", ".join(f"{t}={np.round(c).astype(int).tolist()} " for t, c in self.centers.items())
            + f"| {int(sizes[order[0]])}/{int(sizes[order[1]])} samples"
            + (f", {int(sum(sizes[order[2:]]))} 'other' (referee etc.)" if k > 2 else "")
        )

    def classify(self, color: np.ndarray | None) -> str | None:
        if color is None:
            return None
        best, best_d = None, 1e9
        for t, c in self.centers.items():
            d = float(np.linalg.norm(color - c))
            if d < best_d:
                best, best_d = t, d
        for c in self.others:
            if float(np.linalg.norm(color - c)) < best_d:
                return None
        return best


# ---------------------------------------------------------------- tracking

@dataclass
class Track:
    id: str
    team: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    last_seen: float = 0.0
    hits: int = 1
    history: list = field(default_factory=list)


class TeamTracker:
    def __init__(self, team: str, max_missing: float = 3.0):
        self.team = team
        self.tracks: list[Track] = []
        self.next_id = 1
        self.max_missing = max_missing

    def update(self, dets: list[Detection], t: float, dt: float):
        for tr in self.tracks:  # predict
            tr.x += tr.vx * dt
            tr.y += tr.vy * dt
            if t - tr.last_seen > 0.5:  # slow down predictions for players we lost
                tr.vx *= 0.8
                tr.vy *= 0.8
        gate = 2.0 + 9.0 * dt
        pairs = sorted(
            ((math.hypot(tr.x - d.pos[0], tr.y - d.pos[1]), i, j) for i, tr in enumerate(self.tracks) for j, d in enumerate(dets)),
            key=lambda p: p[0],
        )
        used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if dist > gate or i in used_t or j in used_d:
                continue
            used_t.add(i)
            used_d.add(j)
            tr, d = self.tracks[i], dets[j]
            span = max(dt, t - tr.last_seen)
            nx, ny = d.pos
            # Position: trust the detection; velocity: smoothed change since last seen.
            prev_x, prev_y = tr.history[-1] if tr.history else (nx, ny)
            vx, vy = (nx - prev_x) / span, (ny - prev_y) / span
            tr.vx, tr.vy = 0.5 * tr.vx + 0.5 * vx, 0.5 * tr.vy + 0.5 * vy
            tr.x, tr.y = nx, ny
            tr.last_seen = t
            tr.hits += 1
            tr.history.append((nx, ny))
        for j, d in enumerate(dets):
            if j not in used_d:
                self.tracks.append(Track(id=f"{self.team}{self.next_id}", team=self.team, x=d.pos[0], y=d.pos[1], last_seen=t, history=[d.pos]))
                self.next_id += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last_seen <= self.max_missing]
        # Merge duplicate tracks (one player seen as two blobs): keep the more established one.
        self.tracks.sort(key=lambda tr: -tr.hits)
        kept: list[Track] = []
        for tr in self.tracks:
            if all(math.hypot(tr.x - k.x, tr.y - k.y) > 1.0 for k in kept):
                kept.append(tr)
        self.tracks = kept

    def players(self, t: float, length: float, width: float):
        out = []
        for tr in self.tracks:
            if tr.hits < 3:
                continue  # ignore flickers
            missing = t - tr.last_seen
            conf = 1.0 if missing < 0.01 else math.exp(-missing / 1.5)
            if conf < 0.15:
                continue
            out.append(
                {
                    "id": tr.id,
                    "team": tr.team,
                    "x": round(min(max(tr.x, 0), length), 2),
                    "y": round(min(max(tr.y, 0), width), 2),
                    "vx": round(tr.vx, 2),
                    "vy": round(tr.vy, 2),
                    "visible": missing < 0.01,
                    "confidence": round(conf, 2),
                }
            )
        return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default="moments.json", help="Output JSON for the board (default moments.json)")
    ap.add_argument("--length", type=float, default=105, help="Pitch length in meters")
    ap.add_argument("--width", type=float, default=68, help="Pitch width in meters")
    ap.add_argument("--calib", default=None, help="Calibration file (default: <video>.calib.json)")
    ap.add_argument("--corners", default=None, help='Skip clicking: "x,y;x,y;x,y;x,y" far-left, far-right, near-right, near-left')
    ap.add_argument("--start", type=float, default=0, help="Start time, seconds")
    ap.add_argument("--end", type=float, default=None, help="End time, seconds")
    ap.add_argument("--fps", type=float, default=5, help="Frames analyzed per second (default 5)")
    ap.add_argument("--every", type=float, default=1, help="Write one snapshot every N seconds (default 1; smaller = smoother playback)")
    ap.add_argument("--a-color", default=None, help="Your team's shirt color as hex, e.g. '#d62828' (becomes team A)")
    ap.add_argument("--a-attacks", choices=["auto", "right", "left"], default="auto", help="Which way team A attacks in the first half")
    ap.add_argument("--halftime", type=float, default=None, help="Video time (s) when the second half starts: directions flip")
    ap.add_argument("--min-area", type=float, default=None, help="Smallest player blob in pixels (auto if omitted)")
    ap.add_argument("--preview", default=None, help="Write an annotated preview video here, to check the tracking")
    args = ap.parse_args()
    if args.calib is None:
        args.calib = os.path.splitext(args.video)[0] + ".calib.json"

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Can't open {args.video}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / vfps
    end = min(args.end or total, total)
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    ok, frame = cap.read()
    if not ok:
        sys.exit("Can't read the first frame.")
    H, img_corners = get_homography(args, frame)
    Hinv = np.linalg.inv(H)

    # Pitch area in the image (with a margin) and the grass color.
    world = np.float32(pitch_corners(args.length, args.width))
    margin = np.float32([[-3, -3], [3, -3], [3, 3], [-3, 3]])
    poly = cv2.perspectiveTransform((world + margin).reshape(-1, 1, 2), Hinv).reshape(-1, 2)
    pitch_mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(pitch_mask, [poly.astype(np.int32)], 255)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    grass_lab = np.median(lab[pitch_mask > 0].reshape(-1, 3), axis=0).astype(np.float32)

    det = Detector(frame.shape, pitch_mask, args.min_area)
    step = max(1, round(vfps / args.fps))
    dt = step / vfps

    # Pass 1: warm up the background model and collect shirt colors.
    print("Pass 1/2: learning the background and shirt colors…")
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    samples: list[np.ndarray] = []
    learn_until = min(end, args.start + 60)
    frame_i = 0
    while True:
        ok = cap.grab()
        if not ok or cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > learn_until:
            break
        frame_i += 1
        if frame_i % step:
            continue
        _, fr = cap.retrieve()
        mask = det.apply(fr)
        if frame_i < step * 10:
            continue
        players, _ = det.detect(fr, mask)
        for d in players:
            c = shirt_color(fr, d, grass_lab)
            if c is not None:
                samples.append(c)
    if len(samples) < 10:
        sys.exit("Found too few players. Is the camera still, and is the calibration right? Try --min-area smaller.")
    teams = TeamClassifier(samples, args.a_color)

    # Pass 2: track and write snapshots.
    print("Pass 2/2: tracking…")
    det = Detector(frame.shape, pitch_mask, args.min_area)
    trackers = {"A": TeamTracker("A"), "B": TeamTracker("B")}
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0, args.start - 3) * 1000)  # a few seconds of background warm-up
    writer = None
    if args.preview:
        writer = cv2.VideoWriter(args.preview, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (frame.shape[1], frame.shape[0]))
    snapshots = []
    mean_x = {"A": [], "B": []}
    ball = None  # (x, y, t_seen)
    next_out = args.start
    frame_i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > end:
            break
        frame_i += 1
        if frame_i % step:
            continue
        _, fr = cap.retrieve()
        mask = det.apply(fr)
        if t < args.start:
            continue
        players, balls = det.detect(fr, mask)
        feet = to_pitch(H, [d.foot_px for d in players])
        by_team: dict[str, list[Detection]] = {"A": [], "B": []}
        for d, p in zip(players, feet):
            d.pos = (float(p[0]), float(p[1]))
            d.team = teams.classify(shirt_color(fr, d, grass_lab))
            if d.team:
                by_team[d.team].append(d)
        for team, trk in trackers.items():
            # One player split into several blobs: keep one detection per ~1 m.
            merged: list[Detection] = []
            for d in sorted(by_team[team], key=lambda d: -d.box[3]):
                if all(math.hypot(d.pos[0] - m.pos[0], d.pos[1] - m.pos[1]) > 1.0 for m in merged):
                    merged.append(d)
            by_team[team] = merged
            trk.update(by_team[team], t, dt)
            if by_team[team]:
                mean_x[team].append(np.mean([d.pos[0] for d in by_team[team]]))

        # Ball: brightest small blob, preferring one near the last ball position.
        if balls:
            bp = to_pitch(H, [(b[0], b[1]) for b in balls])
            scores = []
            for (bx, by, bright), (px, py) in zip(balls, bp):
                s = bright
                if ball is not None:
                    s -= 4 * math.hypot(px - ball[0], py - ball[1])
                scores.append(s)
            k = int(np.argmax(scores))
            if scores[k] > 80:
                ball = (float(bp[k][0]), float(bp[k][1]), t)

        if writer is not None:
            vis = fr.copy()
            cv2.polylines(vis, [poly.astype(np.int32)], True, (255, 255, 255), 1)
            for d in players:
                x, y, w, h = d.box
                col = {"A": (60, 60, 230), "B": (230, 130, 60)}.get(d.team or "", (160, 160, 160))
                cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
            if ball is not None and ball[2] == t:
                bx, by = to_pitch(Hinv, [(ball[0], ball[1])])[0]
                cv2.circle(vis, (int(bx), int(by)), 8, (0, 255, 255), 2)
            cv2.putText(vis, f"t={t:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            writer.write(vis)

        if t + 1e-6 >= next_out:
            next_out += args.every
            snapshots.append({"t": round(t, 2), "_players": trackers["A"].players(t, args.length, args.width) + trackers["B"].players(t, args.length, args.width), "_ball": ball})
        if len(snapshots) and len(snapshots) % 50 == 0 and t + 1e-6 >= next_out - args.every:
            print(f"  {t:.0f}s / {end:.0f}s")

    if writer is not None:
        writer.release()

    # Attack direction: a team defends the half it mostly stands in.
    if args.a_attacks == "auto":
        a_right = (np.mean(mean_x["A"]) if mean_x["A"] else 0) < (np.mean(mean_x["B"]) if mean_x["B"] else 1)
    else:
        a_right = args.a_attacks == "right"

    out = []
    for s in snapshots:
        right = a_right if args.halftime is None or s["t"] < args.halftime else not a_right
        attack = {"A": 1 if right else -1, "B": -1 if right else 1}
        players = s["_players"]
        # Goalkeeper: each team's deepest player, if inside their own box area.
        for team in ("A", "B"):
            own_goal_x = 0 if attack[team] == 1 else args.length
            mine = [p for p in players if p["team"] == team]
            if mine:
                gk = min(mine, key=lambda p: abs(p["x"] - own_goal_x))
                if abs(gk["x"] - own_goal_x) < min(16.5, args.length * 0.16):
                    gk["isGoalkeeper"] = True
        b = s["_ball"]
        if b is None or not players:
            continue  # nothing to analyze yet (no ball seen, or tracking still warming up)
        out.append(
            {
                "t": s["t"],
                "pitch": {"length": args.length, "width": args.width},
                "attack": attack,
                "ball": {"x": round(b[0], 2), "y": round(b[1], 2), "owner": None, "confidence": round(math.exp(-(s["t"] - b[2]) / 1.0), 2)},
                "players": players,
                "source": f"tracker:{os.path.basename(args.video)}",
            }
        )
    with open(args.out, "w") as f:
        json.dump(out, f)
    print(f"Wrote {len(out)} snapshots to {args.out}. Open the board and use Import JSON.")
    if args.preview:
        print(f"Preview video: {args.preview}")


if __name__ == "__main__":
    main()
