#!/usr/bin/env python3
"""Render a fake Veo-style clip: a camera behind the near touchline that pans and zooms to
follow play, with known player positions. Used to test the board's Live detect.

usage: make_synthetic_pan.py out.mp4 truth.json [--seconds 20] [--grass smooth] [--pan fast]
  --grass smooth: little grass texture, like compressed real video (harder to follow the camera)
  --pan fast:     the camera swings faster and further, like following a quick attack
"""
import argparse
import json
import math

import cv2
import numpy as np

L, W = 55.0, 36.0
IMG_W, IMG_H, FPS = 1280, 720, 25
PX = 16  # texture pixels per meter
M = 10  # texture margin around the pitch, meters
CAM = np.array([L / 2, W + 14.0, 9.0])  # camera position (x, y, height)

# Pitch markings, matching packages/vision/src/pitchModel.ts for this size.
S = min(1, L / 105)
BOX_D, BOX_W = 16.5 * S, min(40.32 * S, W * 0.7)
SIX_D, SIX_W = 5.5 * S, min(18.32 * S, W * 0.4)
CIRCLE, SPOT = 9.15 * S, 11 * S


def landmarks():
    cy = W / 2
    out = {
        "corner-fl": (0, 0), "corner-fr": (L, 0), "corner-nr": (L, W), "corner-nl": (0, W),
        "half-far": (L / 2, 0), "half-near": (L / 2, W), "center": (L / 2, cy),
        "circle-far": (L / 2, cy - CIRCLE), "circle-near": (L / 2, cy + CIRCLE),
    }
    for side, x0, d in (("left", 0, 1), ("right", L, -1)):
        out.update({
            f"box-{side}-gl-far": (x0, cy - BOX_W / 2), f"box-{side}-gl-near": (x0, cy + BOX_W / 2),
            f"box-{side}-far": (x0 + d * BOX_D, cy - BOX_W / 2), f"box-{side}-near": (x0 + d * BOX_D, cy + BOX_W / 2),
            f"six-{side}-far": (x0 + d * SIX_D, cy - SIX_W / 2), f"six-{side}-near": (x0 + d * SIX_D, cy + SIX_W / 2),
            f"spot-{side}": (x0 + d * SPOT, cy),
        })
    return out


GRASS = "textured"
PAN = "normal"


def texture(rng):
    tw, th = int((L + 2 * M) * PX), int((W + 2 * M) * PX)
    t = lambda x, y: (int((x + M) * PX), int((y + M) * PX))
    img = np.zeros((th, tw, 3), np.uint8)
    img[:] = (38, 95, 48)
    for i in range(11):  # mowing stripes
        x0, x1 = i * L / 11, (i + 1) * L / 11
        cv2.rectangle(img, t(x0, 0), t(x1, W), (44, 118, 54) if i % 2 else (40, 108, 50), -1)
    # Grass texture: blotches + fine noise, so the camera's motion can be followed.
    low = cv2.resize(rng.normal(0, 1, (th // 24, tw // 24)), (tw, th), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0, 1, (th, tw))
    tex = ((low * 9 + fine * 7) if GRASS == "textured" else (low * 2.5 + fine * 1.0))[..., None]
    img = np.clip(img.astype(np.float32) + tex, 0, 255).astype(np.uint8)
    white = (235, 235, 235)
    lw = max(2, int(0.12 * PX))
    cv2.rectangle(img, t(0, 0), t(L, W), white, lw)
    cv2.line(img, t(L / 2, 0), t(L / 2, W), white, lw)
    cv2.circle(img, t(L / 2, W / 2), int(CIRCLE * PX), white, lw)
    cv2.circle(img, t(L / 2, W / 2), lw, white, -1)
    for x0, d in ((0, 1), (L, -1)):
        cv2.rectangle(img, t(x0, W / 2 - BOX_W / 2), t(x0 + d * BOX_D, W / 2 + BOX_W / 2), white, lw)
        cv2.rectangle(img, t(x0, W / 2 - SIX_W / 2), t(x0 + d * SIX_D, W / 2 + SIX_W / 2), white, lw)
        cv2.circle(img, t(x0 + d * SPOT, W / 2), lw, white, -1)
    # Ad boards beyond the far touchline (things the camera can latch onto, like a real ground).
    for i in range(14):
        x = -M + i * (L + 2 * M) / 14
        color = [(30, 30, 160), (160, 160, 160), (20, 120, 200)][i % 3]
        cv2.rectangle(img, t(x, -4.5), t(x + (L + 2 * M) / 14 - 0.4, -3.0), color, -1)
    return img, t


def camera(time):
    """3x4 projection matrix at time t: pans to follow play and zooms slowly."""
    if PAN == "fast":
        target = np.array([L / 2 + 16 * math.sin(0.55 * time), W / 2 - 2 + 4 * math.sin(0.9 * time), 0.0])
        f = 950 + 260 * math.sin(0.4 * time + 0.5)
    else:
        target = np.array([L / 2 + 13 * math.sin(0.22 * time), W / 2 - 2 + 3 * math.sin(0.4 * time), 0.0])
        f = 950 + 220 * math.sin(0.17 * time + 0.5)
    z = target - CAM
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    K = np.array([[f, 0, IMG_W / 2], [0, f, IMG_H / 2], [0, 0, 1]])
    return K @ np.hstack([R, (-R @ CAM)[:, None]])


def main(out_video, out_truth, seconds=20.0):
    rng = np.random.default_rng(11)
    tex, _ = texture(rng)
    T = np.array([[PX, 0, M * PX], [0, PX, M * PX], [0, 0, 1.0]])  # pitch -> texture
    players = []
    for team, color in (("A", (40, 40, 200)), ("B", (200, 120, 30))):
        for i in range(7):
            base_x = (0.1 + 0.12 * (i % 4)) * L if team == "A" else (0.9 - 0.12 * (i % 4)) * L
            players.append({"team": team, "color": color, "bx": base_x, "by": (0.12 + 0.76 * (i / 6)) * W,
                            "ax": rng.uniform(3, 8), "ay": rng.uniform(2, 4), "f": rng.uniform(0.15, 0.4), "ph": rng.uniform(0, 6.28)})
    players.append({"team": "REF", "color": (20, 220, 230), "bx": L / 2, "by": W / 2, "ax": 6, "ay": 4, "f": 0.2, "ph": 1.0})

    ys, xs = np.mgrid[0:IMG_H, 0:IMG_W]
    vw = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_W, IMG_H))
    frames = []
    lms = landmarks()
    for n in range(int(FPS * seconds)):
        t = n / FPS
        P = camera(t)
        Hpi = P[:, [0, 1, 3]]  # pitch plane (z=0) -> image
        Hit = T @ np.linalg.inv(Hpi)  # image -> texture
        img = cv2.warpPerspective(tex, Hit, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(70, 80, 75))
        # Above the horizon: trees / sky.
        w = Hit[2, 0] * xs + Hit[2, 1] * ys + Hit[2, 2]
        img[w * np.sign(Hit[2, 0] * IMG_W / 2 + Hit[2, 1] * IMG_H + Hit[2, 2]) <= 0] = (90, 110, 95)

        def proj(x, y, z=0.0):
            p = P @ np.array([x, y, z, 1.0])
            return p[0] / p[2], p[1] / p[2]

        states = []
        for p in players:
            x = p["bx"] + p["ax"] * math.sin(p["f"] * t + p["ph"])
            y = p["by"] + p["ay"] * math.cos(0.8 * p["f"] * t + p["ph"])
            states.append((y, x, p))
        truth = []
        for y, x, p in sorted(states, key=lambda s: s[0]):  # far players first
            fx, fy = proj(x, y)
            hx, hy = proj(x, y, 1.8)
            h = fy - hy
            w_ = max(6, h / 3)
            if -w_ < fx < IMG_W + w_ and hy < IMG_H and fy > 0:
                r = lambda a, b: (int(round(a)), int(round(b)))
                cv2.rectangle(img, r(fx - w_ / 2, fy - h * 0.85), r(fx + w_ / 2, fy - h * 0.5), p["color"], -1)  # shirt
                cv2.rectangle(img, r(fx - w_ / 2, fy - h * 0.5), r(fx + w_ / 2, fy - h * 0.28), (30, 30, 30), -1)  # shorts
                cv2.rectangle(img, r(fx - w_ / 3, fy - h * 0.28), r(fx + w_ / 3, fy), (150, 170, 200), -1)  # legs
                cv2.circle(img, r(fx, fy - h * 0.92), max(2, int(w_ / 3)), (140, 170, 210), -1)  # head
            if p["team"] != "REF":
                truth.append({"team": p["team"], "x": x, "y": y, "inFrame": bool(0 <= fx < IMG_W and 0 <= fy < IMG_H)})
        bx, by = L / 2 + 13 * math.sin(0.22 * t) + 2, W / 2 + 8 * math.sin(0.5 * t)
        bpx, bpy = proj(bx, by)
        cv2.circle(img, (int(bpx), int(bpy)), max(3, int(0.22 * (proj(bx, by, 1.0)[1] - bpy) * -1)), (255, 255, 255), -1)
        noise = rng.normal(0, 2.5, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        vw.write(img)
        frames.append({"t": t, "players": truth, "ball": [bx, by], "H": (Hpi / Hpi[2, 2]).flatten().tolist()})
    vw.release()
    P0 = camera(0)
    first = {}
    for k, (x, y) in lms.items():
        p = P0 @ np.array([x, y, 0, 1.0])
        u, v = p[0] / p[2], p[1] / p[2]
        if p[2] > 0 and 5 < u < IMG_W - 5 and 5 < v < IMG_H - 5:
            first[k] = [u, v]
    with open(out_truth, "w") as f:
        json.dump({"length": L, "width": W, "fps": FPS, "size": [IMG_W, IMG_H], "landmarksFrame0": first, "frames": frames}, f)
    print(f"wrote {out_video}; landmarks visible in frame 0: {sorted(first)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("truth")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--grass", choices=["textured", "smooth"], default="textured")
    ap.add_argument("--pan", choices=["normal", "fast"], default="normal")
    a = ap.parse_args()
    GRASS, PAN = a.grass, a.pan
    main(a.video, a.truth, a.seconds)
