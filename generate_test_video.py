#!/usr/bin/env python3
"""
Generates a CCTV-style test video of a conveyor belt (synthetic, so ground truth is known).

What makes it hard (on purpose):
  * off-angle camera (perspective), 960x540, sensor noise, blur, compression
  * objects of different size/colour, UNEVEN spacing, some TOUCHING (only a thin seam between them)
  * belt speed changes: ramps, jitter, slow-down, FULL STOP (~4 s), restart
  * lighting: slow brightness drift, a sudden flicker, a sudden dark dip
  * one trailing object slips on the belt (moves slower than the belt)

Outputs: data/conveyor_demo.mp4, data/calibration.json, data/ground_truth.json
"""
import argparse, json, os, subprocess, shutil
import numpy as np, cv2

FPS = 25
IMG_W, IMG_H = 960, 540
PX_PER_CM = 5.0                       # world scale: 5 px = 1 cm
WORLD_W, WORLD_H = 1000, 400          # 200 cm x 80 cm world patch
BELT_Y0, BELT_Y1 = 20, 380            # belt surface rows (rails outside) -> 72 cm wide
COUNT_LINE_CM = 120.0

# perspective: world corners -> image corners (camera looks from the side/above, off-angle)
WORLD_CORNERS = np.float32([[0, 0], [WORLD_W, 0], [WORLD_W, WORLD_H], [0, WORLD_H]])
IMAGE_CORNERS = np.float32([[175, 150], [805, 112], [915, 445], [45, 488]])


def belt_speed_cm_s(t, rng_noise):
    """Ground-truth belt speed profile (cm/s)."""
    pts = [(0, 28), (10, 30), (25, 30), (31, 11), (35, 11), (36.5, 0), (41, 0),
           (46, 34), (58, 34), (65, 24), (70, 24)]
    ts, vs = zip(*pts)
    v = float(np.interp(t, ts, vs))
    if v > 0.5:
        v += rng_noise(t)             # small natural fluctuation
    return max(v, 0.0)


def build_belt_texture(rng):
    h = BELT_Y1 - BELT_Y0
    base = 62 + rng.normal(0, 7, (h, WORLD_W)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 1.1)
    for _ in range(260):              # scuffs / dirt, gives texture to track
        x, y = rng.integers(0, WORLD_W), rng.integers(0, h)
        cv2.circle(base, (int(x), int(y)), int(rng.integers(1, 4)), float(rng.integers(40, 80)), -1)
    for x in range(0, WORLD_W, 50):   # belt ribs/cleats
        cv2.rectangle(base, (x, 0), (x + 5, h), 44, -1)
        cv2.rectangle(base, (x + 6, 0), (x + 7, h), 74, -1)
    tex = np.clip(base, 0, 255)
    tex3 = np.dstack([tex + 2, tex, tex - 1])      # near-neutral grey
    return np.clip(tex3, 0, 255).astype(np.float32)


def shifted(tex, off_px):
    """Sub-pixel circular shift along x."""
    i = int(np.floor(off_px)); f = off_px - i
    a = np.roll(tex, i, axis=1); b = np.roll(tex, i + 1, axis=1)
    return a * (1 - f) + b * f


PALETTE = [(70, 120, 175), (225, 225, 225), (200, 110, 40), (50, 55, 200),
           (60, 165, 70), (40, 200, 230), (40, 130, 240), (175, 90, 130), (150, 175, 60)]


def make_objects(rng, n):
    objs, cursor = [], 0.0            # cursor = how far behind x=0 the next object's right edge sits
    for i in range(n):
        w = int(rng.integers(45, 100)); h = int(rng.integers(55, 130))
        mode = rng.choice(["touch", "near", "far", "far"], p=[0.22, 0.2, 0.3, 0.28]) if i else "far"
        gap = {"touch": 0, "near": int(rng.integers(8, 25)), "far": int(rng.integers(90, 420))}[mode]
        if i == 0: gap = 40
        cursor += gap
        y = int(rng.integers(BELT_Y0 + 12, BELT_Y1 - h - 12))
        x0 = -cursor - w              # left edge at t=0
        cursor += w
        objs.append(dict(id=i, x0=float(x0), y=y, w=w, h=h, color=PALETTE[i % len(PALETTE)],
                         slip=1.0, mode=str(mode)))
    objs[-1]["slip"] = 0.90           # trailing object slips on the belt
    return objs


def draw_box(world, x, y, w, h, color):
    x = int(round(x)); c = np.array(color, np.float32)
    cv2.rectangle(world, (x + 5, y + 6), (x + w + 5, y + h + 6), (25, 25, 25), -1)       # shadow
    cv2.rectangle(world, (x, y), (x + w, y + h), tuple(float(v) * 0.30 for v in c), -1)  # dark rim = seam
    ix0, iy0, ix1, iy1 = x + 4, y + 4, x + w - 4, y + h - 4
    if ix1 > ix0 and iy1 > iy0:
        cv2.rectangle(world, (ix0, iy0), (ix1, iy1), tuple(float(v) for v in c), -1)
        cv2.rectangle(world, (ix0, iy0), (ix1, iy0 + (iy1 - iy0) // 5), tuple(min(255., float(v) * 1.12) for v in c), -1)
        cy = (iy0 + iy1) // 2                                                             # packing tape
        cv2.rectangle(world, (ix0, cy - 4), (ix1, cy + 4), tuple(min(255., float(v) * 0.85 + 30) for v in c), -1)
        cv2.rectangle(world, (ix0 + 8, iy1 - 22), (ix0 + 30, iy1 - 8), (235, 235, 235), -1)  # label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data"); ap.add_argument("--duration", type=float, default=68)
    ap.add_argument("--objects", type=int, default=26); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tex = build_belt_texture(rng)
    objs = make_objects(rng, a.objects)

    Hm = cv2.getPerspectiveTransform(WORLD_CORNERS, IMAGE_CORNERS)
    belt_world = np.float32([[0, BELT_Y0], [WORLD_W, BELT_Y0], [WORLD_W, BELT_Y1], [0, BELT_Y1]])
    belt_img = cv2.perspectiveTransform(belt_world[None], Hm)[0]
    json.dump(dict(calib_points_px=belt_img.round(2).tolist(), belt_length_cm=WORLD_W / PX_PER_CM,
                   belt_width_cm=(BELT_Y1 - BELT_Y0) / PX_PER_CM, count_line_cm=COUNT_LINE_CM),
              open(os.path.join(a.out, "calibration.json"), "w"), indent=2)

    # static scene: factory floor + safety line + a pallet
    floor = np.full((IMG_H, IMG_W, 3), 118, np.float32) + rng.normal(0, 5, (IMG_H, IMG_W, 3))
    floor = cv2.GaussianBlur(floor, (0, 0), 1.5)
    cv2.line(floor, (0, 520), (IMG_W, 505), (40, 190, 220), 6)
    cv2.rectangle(floor, (790, 20), (940, 90), (70, 105, 140), -1)
    mask_world = np.full((WORLD_H, WORLD_W), 255, np.uint8)
    mask_img = cv2.warpPerspective(mask_world, Hm, (IMG_W, IMG_H)).astype(np.float32)[..., None] / 255.0
    rails = np.full((WORLD_H, WORLD_W, 3), 175, np.float32)
    rails[::, :, :] += np.random.default_rng(1).normal(0, 3, (WORLD_H, WORLD_W, 1))
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W]
    vign = 1 - 0.22 * (((xx - IMG_W / 2) / (IMG_W / 2)) ** 2 + ((yy - IMG_H / 2) / (IMG_H / 2)) ** 2)

    noise_phase = rng.uniform(0, 6.28, 3)
    jitter = lambda t: 0.7 * np.sin(1.3 * t + noise_phase[0]) + 0.4 * np.sin(3.1 * t + noise_phase[1])

    tmp = os.path.join(a.out, "_raw.mp4")
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (IMG_W, IMG_H))
    n_frames = int(a.duration * FPS); dt = 1 / FPS
    dist_px = 0.0
    gt_belt, crossed = [], {}
    line_px = COUNT_LINE_CM * PX_PER_CM
    for k in range(n_frames):
        t = k * dt
        v = belt_speed_cm_s(t, jitter)
        dist_px += v * PX_PER_CM * dt
        gt_belt.append(round(v, 3))
        world = rails.copy()
        world[BELT_Y0:BELT_Y1] = shifted(tex, dist_px % WORLD_W)
        for o in objs:
            x = o["x0"] + o["slip"] * dist_px
            if x + o["w"] < 0 or x > WORLD_W: pass
            else: draw_box(world, x, o["y"], o["w"], o["h"], o["color"])
            if o["id"] not in crossed and x + o["w"] / 2 >= line_px:
                crossed[o["id"]] = dict(id=o["id"], t_cross=round(t, 3),
                                        speed_cm_s=round(o["slip"] * v, 3), slip=o["slip"], mode=o["mode"],
                                        w_cm=o["w"] / PX_PER_CM, h_cm=o["h"] / PX_PER_CM)
        warped = cv2.warpPerspective(world, Hm, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
        img = floor * (1 - mask_img) + warped * mask_img
        gain = 0.93 + 0.10 * np.sin(2 * np.pi * t / 30)
        if 20.0 <= t < 20.4: gain *= 1.28                                   # flash
        if 44.0 <= t < 45.4: gain *= 0.55 + 0.45 * abs((t - 44.7) / 0.7)   # sudden dip
        img = cv2.GaussianBlur(img * vign[..., None] * gain, (0, 0), 0.8)
        img += rng.normal(0, 4.0, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.putText(img, f"CAM-03  2026-12-09  08:{int(t)//60:02d}:{int(t)%60:02d}", (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        vw.write(img)
        if k in (40, 700, 1000, 1300): cv2.imwrite(f"sample_frames/raw_frame_{k:04d}.jpg", img)
    vw.release()

    final = os.path.join(a.out, "conveyor_demo.mp4")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-crf", "27",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", final], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, final)
    gt = dict(fps=FPS, n_frames=n_frames, count_line_cm=COUNT_LINE_CM, total_objects_crossed=len(crossed),
              belt_speed_cm_s_per_frame=gt_belt, objects=sorted(crossed.values(), key=lambda o: o["t_cross"]))
    json.dump(gt, open(os.path.join(a.out, "ground_truth.json"), "w"))
    print(f"video: {final}  frames={n_frames}  objects crossing line={len(crossed)} of {len(objs)}")
    print("touching/near/far:", {m: sum(o['mode'] == m for o in objs) for m in ('touch', 'near', 'far')})


if __name__ == "__main__":
    main()
