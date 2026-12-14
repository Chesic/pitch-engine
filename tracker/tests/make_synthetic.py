#!/usr/bin/env python3
"""Render a fake fixed-camera 7v7 clip with known player positions, for testing track.py."""
import json
import math
import sys

import cv2
import numpy as np

L, W = 55.0, 36.0
IMG_W, IMG_H, FPS, SECONDS = 1280, 720, 25, 20
# Where the pitch corners land in the image (far-left, far-right, near-right, near-left).
CORNERS = [[240, 170], [1040, 170], [1240, 680], [40, 680]]
H = cv2.getPerspectiveTransform(np.float32([[0, 0], [L, 0], [L, W], [0, W]]), np.float32(CORNERS))


def proj(x, y):
    p = cv2.perspectiveTransform(np.float32([[[x, y]]]), H)[0][0]
    return int(p[0]), int(p[1])


def background():
    img = np.zeros((IMG_H, IMG_W, 3), np.uint8)
    img[:] = (40, 90, 50)
    for i in range(11):  # mowing stripes
        x0, x1 = i * L / 11, (i + 1) * L / 11
        pts = np.int32([proj(x0, 0), proj(x1, 0), proj(x1, W), proj(x0, W)])
        cv2.fillPoly(img, [pts], (45, 120, 55) if i % 2 else (40, 110, 50))
    white = (235, 235, 235)
    cv2.polylines(img, [np.int32([proj(0, 0), proj(L, 0), proj(L, W), proj(0, W)])], True, white, 2)
    cv2.line(img, proj(L / 2, 0), proj(L / 2, W), white, 2)
    return img


def main(out_video, out_truth):
    rng = np.random.default_rng(7)
    players = []
    for team, color in (("A", (40, 40, 200)), ("B", (200, 120, 30))):
        for i in range(7):
            base_x = (0.1 + 0.12 * (i % 4)) * L if team == "A" else (0.9 - 0.12 * (i % 4)) * L
            players.append({"team": team, "color": color, "bx": base_x, "by": (0.15 + 0.7 * (i / 6)) * W,
                            "ax": rng.uniform(3, 8), "ay": rng.uniform(2, 5), "f": rng.uniform(0.15, 0.4), "ph": rng.uniform(0, 6.28)})
    players.append({"team": "REF", "color": (20, 220, 230), "bx": L / 2, "by": W / 2, "ax": 6, "ay": 4, "f": 0.2, "ph": 1.0})

    bg = background()
    vw = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_W, IMG_H))
    truth = []
    for n in range(FPS * SECONDS):
        t = n / FPS
        img = bg.copy()
        frame_truth = []
        states = []
        for p in players:
            x = p["bx"] + p["ax"] * math.sin(p["f"] * t + p["ph"])
            y = p["by"] + p["ay"] * math.cos(0.8 * p["f"] * t + p["ph"])
            states.append((y, x, p))
        for y, x, p in sorted(states, key=lambda s: s[0]):  # draw far players first
            fx, fy = proj(x, y)
            h = int(28 + 30 * (fy - 170) / 510)  # taller when nearer
            w = max(8, h // 3)
            cv2.rectangle(img, (fx - w // 2, fy - h), (fx + w // 2, fy - int(h * 0.5)), p["color"], -1)  # shirt
            cv2.rectangle(img, (fx - w // 2, fy - int(h * 0.5)), (fx + w // 2, fy - int(h * 0.25)), (30, 30, 30), -1)  # shorts
            cv2.rectangle(img, (fx - w // 3, fy - int(h * 0.25)), (fx + w // 3, fy), (150, 170, 200), -1)  # legs
            cv2.circle(img, (fx, fy - h - w // 3), max(3, w // 3), (140, 170, 210), -1)  # head
            if p["team"] != "REF":
                frame_truth.append({"team": p["team"], "x": x, "y": y})
        bx, by = L / 2 + 15 * math.sin(0.3 * t), W / 2 + 10 * math.sin(0.5 * t)
        cv2.circle(img, proj(bx, by), 4, (255, 255, 255), -1)
        noise = rng.normal(0, 3, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(img)
        truth.append({"t": t, "players": frame_truth, "ball": [bx, by]})
    vw.release()
    with open(out_truth, "w") as f:
        json.dump({"corners": CORNERS, "length": L, "width": W, "frames": truth}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
