#!/usr/bin/env python3
"""
Real-time conveyor belt counter  (OpenCV + NumPy + SciPy, CPU only, no trained model)

Outputs, live, from one CCTV camera:
  1) number of objects that have passed a virtual count line
  2) speed of every object  (cm/s)
  3) speed of the belt      (cm/s)   + RUNNING / STOPPED state

Pipeline (per frame)
  1. RECTIFY      4 calibration points (belt corners) -> homography -> top-down metric view (5 px = 1 cm).
                  Everything after this works in cm, so the off-angle camera stops mattering.
  2. DETECT       belt is a neutral dark surface; an object is whatever is brighter or more colourful than the
                  belt *in this frame* (reference levels re-estimated every frame -> robust to light changes).
                  Touching objects: seams split the blob; if blob is still too long it is split by size prior.
  3. BELT SPEED   Lucas-Kanade optical flow on belt texture (points NOT on objects), median of displacements,
                  forward-backward check, EMA smoothing. Independent of objects -> works when belt is empty.
  4. TRACK        Hungarian matching. Each track is *predicted to move with the belt* (belt flow), so a
                  slowdown/stop/restart doesn't break identities and an object hidden in a merged blob keeps
                  coasting until it re-appears.
  5. OBJECT SPEED linear fit of position vs. time over last ~0.6 s (only while fully inside the view).
  6. COUNT        a confirmed track is counted exactly once when its centre crosses the count line.
"""
import argparse, csv, json, os, time
from collections import deque
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PX_PER_CM = 5.0


# ----------------------------------------------------------------------------- geometry
class Rectifier:
    def __init__(self, cfg):
        self.L, self.W = cfg["belt_length_cm"], cfg["belt_width_cm"]
        self.size = (int(self.L * PX_PER_CM), int(self.W * PX_PER_CM))
        src = np.float32(cfg["calib_points_px"])               # TL, TR, BR, BL of belt surface in the image
        dst = np.float32([[0, 0], [self.size[0], 0], [self.size[0], self.size[1]], [0, self.size[1]]])
        self.H = cv2.getPerspectiveTransform(src, dst)
        self.Hinv = np.linalg.inv(self.H)

    def warp(self, frame):
        return cv2.warpPerspective(frame, self.H, self.size, flags=cv2.INTER_LINEAR)

    def cm_to_img(self, pts_cm):
        p = np.float32(pts_cm).reshape(-1, 1, 2) * PX_PER_CM
        return cv2.perspectiveTransform(p, self.Hinv).reshape(-1, 2)


# ----------------------------------------------------------------------------- belt speed
class BeltSpeed:
    def __init__(self, alpha=0.4, stop_thr=0.8):
        self.prev = None; self.prev_fg = None
        self.v = 0.0; self.alpha = alpha; self.stop_thr = stop_thr
        self.dx_cm = 0.0                 # displacement of the belt during the last frame (for tracker prediction)
        self.conf = 0.0

    def update(self, gray, dt, fg_mask):
        meas = None
        if self.prev is not None and dt > 0:
            h, w = gray.shape
            m = np.full((h, w), 255, np.uint8)
            m[:, :40] = 0; m[:, -40:] = 0; m[:12] = 0; m[-12:] = 0
            if self.prev_fg is not None:
                m[cv2.dilate(self.prev_fg, np.ones((15, 15), np.uint8)) > 0] = 0
            p0 = cv2.goodFeaturesToTrack(self.prev, 250, 0.01, 8, mask=m)
            if p0 is not None and len(p0) >= 12:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None, winSize=(21, 21), maxLevel=3)
                pb, stb, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, winSize=(21, 21), maxLevel=3)
                ok = (st[:, 0] == 1) & (stb[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 0.6)
                if ok.sum() >= 10:
                    d = (p1 - p0)[ok][:, 0, :]
                    med = np.median(d[:, 0]); mad = np.median(np.abs(d[:, 0] - med)) + 0.05
                    inl = np.abs(d[:, 0] - med) < 4 * mad + 0.3
                    if inl.sum() >= 8:
                        meas = float(np.median(d[inl, 0])) / PX_PER_CM / dt
                        self.conf = inl.sum() / len(d)
        if meas is not None:
            self.v = meas if self.v == 0 and abs(meas) > 3 else (1 - self.alpha) * self.v + self.alpha * meas
        if abs(self.v) < self.stop_thr: self.v_disp = 0.0
        self.dx_cm = (self.v if abs(self.v) >= self.stop_thr else 0.0) * dt
        self.prev, self.prev_fg = gray, fg_mask
        return self.v

    @property
    def running(self):
        return abs(self.v) >= self.stop_thr


# ----------------------------------------------------------------------------- detection
class Detector:
    def __init__(self, cfg):
        self.min_area = cfg.get("min_area_cm2", 30.0) * PX_PER_CM ** 2
        self.max_len = cfg.get("max_len_cm", 23.0) * PX_PER_CM
        self.lum_ratio = cfg.get("lum_ratio", 1.38)
        self.chroma_thr = cfg.get("chroma_thr", 16.0)
        self.typ_len = deque(maxlen=40)

    def detect(self, rect_bgr):
        blur = cv2.GaussianBlur(rect_bgr, (3, 3), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        # belt reference measured in THIS frame -> lighting changes cancel out.
        # belt is the darkest large thing in view: use low percentile of luminance, median chroma of dark pixels.
        l_ref = max(np.percentile(L[::3, ::3], 35), 1.0)
        dark = L < np.percentile(L[::3, ::3], 50)
        a_ref, b_ref = np.median(a[dark]), np.median(b[dark])
        chroma = np.hypot(a - a_ref, b - b_ref)
        # object = brighter OR more colourful than belt, but NOT darker than the belt (dark seams/shadows between
        # touching boxes must stay background, otherwise touching boxes fuse into one blob)
        fg = (((L / l_ref > self.lum_ratio) | (chroma > self.chroma_thr)) & (L / l_ref > 0.62)).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lbl, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=4)
        dets = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area: continue
            comp = (lbl == i)
            parts = self._split(comp, x, y, w, h, L)
            for (px, py, pw, ph, pa, cx, cy) in parts:
                dets.append(dict(cx=cx / PX_PER_CM, cy=cy / PX_PER_CM, x0=px / PX_PER_CM, x1=(px + pw) / PX_PER_CM,
                                 y0=py / PX_PER_CM, y1=(py + ph) / PX_PER_CM, area=pa / PX_PER_CM ** 2))
        return dets, fg

    def _single(self, comp, x, y, w, h):
        ys, xs = np.nonzero(comp[y:y + h, x:x + w])
        return (x, y, w, h, len(xs), x + xs.mean(), y + ys.mean())

    def _split(self, comp, x, y, w, h, L):
        """Seams already split most touching objects. A blob that is still too long gets cut by size prior."""
        if w <= self.max_len:
            return [self._single(comp, x, y, w, h)]
        typ = 0.6 * self.max_len
        sub = comp[y:y + h, x:x + w]
        prof = np.array([L[y:y + h, x + j][sub[:, j]].mean() if sub[:, j].any() else 1e9 for j in range(w)])
        prof = np.convolve(np.where(prof > 1e8, np.nan_to_num(prof, nan=0) * 0 + np.median(prof[prof < 1e8]), prof),
                           np.ones(5) / 5, mode="same")
        # 1) real seams: columns clearly darker than the box faces on both sides
        cuts, minsep, win = [], int(4.0 * PX_PER_CM), 15
        for j in range(minsep, w - minsep):
            if prof[j] == prof[max(j - win, 0):j + win + 1].min():
                left, right = prof[max(j - 3 * win, 0):j].max(), prof[j + 1:j + 3 * win + 1].max()
                if min(left, right) - prof[j] > 10 and (not cuts or j - cuts[-1] >= minsep):
                    cuts.append(j)
        # 2) no seam visible: fall back to size prior (equal parts)
        if not cuts:
            k = max(2, int(round(w / typ)))
            for q in range(1, k):
                cuts.append(int(q * w / k))
        edges = [0] + cuts + [w]
        out = []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            part = np.zeros_like(comp); part[y:y + h, x + e0:x + e1] = sub[:, e0:e1]
            if part.sum() < self.min_area: continue
            ys, xs = np.nonzero(part)
            out.append((xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs), xs.mean(), ys.mean()))
        return out


# ----------------------------------------------------------------------------- tracking
class Track:
    _next = 1
    def __init__(self, det, t):
        self.id = None; self.tmp = Track._next; Track._next += 1
        self.cx, self.cy = det["cx"], det["cy"]; self.det = det
        self.hist = deque(maxlen=40); self.hist.append((t, self.cx))
        self.hits, self.miss = 1, 0
        self.confirmed = False; self.counted = False
        self.speed = None; self.speed_sum = 0.0; self.speed_n = 0
        self.born_x = det["cx"]; self.prev_cx = det["cx"]
        self.cross_speed = None; self.cross_t = None; self.cross_belt = None


class Tracker:
    def __init__(self, cfg, belt_len):
        self.tracks = []; self.count = 0; self.next_id = 1
        self.line = cfg["count_line_cm"]; self.belt_len = belt_len
        self.gate = cfg.get("match_gate_cm", 14.0); self.max_miss = cfg.get("max_miss_frames", 40)
        self.events = []

    def update(self, dets, belt_dx_cm, t, belt_v):
        for tr in self.tracks:                              # predict: ride with the belt
            tr.prev_cx = tr.cx; tr.cx += belt_dx_cm
        if self.tracks and dets:
            cost = np.array([[np.hypot(tr.cx - d["cx"], tr.cy - d["cy"]) for d in dets] for tr in self.tracks])
            ri, ci = linear_sum_assignment(cost)
        else:
            ri, ci = [], []
        matched_t, matched_d = set(), set()
        for r, c in zip(ri, ci):
            if cost[r, c] > self.gate: continue
            tr, d = self.tracks[r], dets[c]
            tr.cx, tr.cy, tr.det = d["cx"], d["cy"], d
            tr.hits += 1; tr.miss = 0
            if tr.hits >= 3 and not tr.confirmed:
                tr.confirmed = True
            fully_in = d["x0"] > 1.0 and d["x1"] < self.belt_len - 1.0
            if fully_in:
                tr.hist.append((t, tr.cx)); self._fit_speed(tr)
            matched_t.add(r); matched_d.add(c)
        for r, tr in enumerate(self.tracks):
            if r not in matched_t: tr.miss += 1
        for c, d in enumerate(dets):
            if c not in matched_d: self.tracks.append(Track(d, t))
        # count line crossing (once per object)
        for tr in self.tracks:
            if tr.confirmed and not tr.counted and tr.born_x < self.line <= tr.cx and tr.prev_cx < self.line:
                tr.counted = True; self.count += 1; tr.id = self.next_id; self.next_id += 1
                tr.cross_t = t; tr.cross_speed = tr.speed
                self.events.append(dict(id=tr.id, t=round(t, 3), speed_cm_s=None if tr.speed is None else round(tr.speed, 2)))
            if tr.confirmed and tr.id is None and tr.cx >= self.line:   # confirmed after the line: do not count
                tr.counted = True
        # object speed averaged over its stay (for the log)
        for tr in self.tracks:
            if tr.speed is not None and tr.counted: tr.speed_sum += tr.speed; tr.speed_n += 1
        # duplicate suppression: a coasting (unmatched) track sitting on top of a matched track is a ghost
        # (e.g. a spurious track spawned for one frame) -> drop it, hand over its 'counted' state
        live = [tr for tr in self.tracks if tr.miss == 0]
        for tr in self.tracks:
            if tr.miss > 0:
                for o in live:
                    if abs(tr.cx - o.cx) < 5.0 and abs(tr.cy - o.cy) < 5.0:
                        if tr.counted and not o.counted and tr.id is not None:
                            o.counted, o.id = True, tr.id
                        tr.miss = 10 ** 6
                        break
        self.tracks = [tr for tr in self.tracks
                       if tr.miss <= (self.max_miss if tr.confirmed else 2) and tr.cx < self.belt_len + 15]

    @staticmethod
    def _fit_speed(tr):
        h = [p for p in tr.hist if p[0] >= tr.hist[-1][0] - 0.6]
        if len(h) >= 5:
            ts = np.array([p[0] for p in h]); xs = np.array([p[1] for p in h])
            tr.speed = float(np.polyfit(ts - ts.mean(), xs, 1)[0])

    def visible(self):
        return [tr for tr in self.tracks if tr.confirmed and tr.miss == 0]


# ----------------------------------------------------------------------------- drawing
def draw(frame, rect, rect_img, fg, tracker, belt, count_line, fps_proc, t):
    out = frame.copy()
    poly = rect.cm_to_img([[0, 0], [rect.L, 0], [rect.L, rect.W], [0, rect.W]]).astype(np.int32)
    cv2.polylines(out, [poly], True, (255, 200, 0), 1, cv2.LINE_AA)
    la = rect.cm_to_img([[count_line, 0], [count_line, rect.W]]).astype(int)
    cv2.line(out, tuple(la[0]), tuple(la[1]), (0, 255, 255), 2, cv2.LINE_AA)
    for tr in tracker.visible():
        d = tr.det
        box = rect.cm_to_img([[d["x0"], d["y0"]], [d["x1"], d["y0"]], [d["x1"], d["y1"]], [d["x0"], d["y1"]]]).astype(np.int32)
        col = (0, 255, 0) if tr.counted and tr.id else (0, 165, 255)
        cv2.polylines(out, [box], True, col, 2, cv2.LINE_AA)
        lab = (f"#{tr.id}" if tr.id else "new") + (f" {tr.speed:.1f}cm/s" if tr.speed is not None else " --")
        x, y = box[:, 0].min(), box[:, 1].min() - 6
        cv2.putText(out, lab, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, lab, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    # HUD
    cv2.rectangle(out, (10, 38), (330, 140), (0, 0, 0), -1); cv2.rectangle(out, (10, 38), (330, 140), (90, 90, 90), 1)
    state = "RUNNING" if belt.running else "STOPPED"
    cv2.putText(out, f"OBJECTS PASSED : {tracker.count}", (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, f"BELT SPEED    : {max(belt.v, 0):5.1f} cm/s", (20, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"BELT STATE    : {state}", (20, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (80, 255, 80) if belt.running else (60, 60, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"proc {fps_proc:4.0f} fps", (20, 133), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
    # inset: top-down metric view with detections
    ins = cv2.resize(rect_img, (400, int(400 * rect_img.shape[0] / rect_img.shape[1])))
    s = 400 / rect_img.shape[1]
    for tr in tracker.visible():
        d = tr.det
        cv2.rectangle(ins, (int(d["x0"] * PX_PER_CM * s), int(d["y0"] * PX_PER_CM * s)),
                      (int(d["x1"] * PX_PER_CM * s), int(d["y1"] * PX_PER_CM * s)), (0, 255, 0), 1)
    cv2.line(ins, (int(count_line * PX_PER_CM * s),) + (0,), (int(count_line * PX_PER_CM * s), ins.shape[0]), (0, 255, 255), 1)
    h, w = out.shape[:2]
    out[h - ins.shape[0] - 8 - 0:h - 8, 8:8 + 400] = ins  # inset bottom-left
    cv2.rectangle(out, (8, h - ins.shape[0] - 8), (408, h - 8), (200, 200, 200), 1)
    return out


# ----------------------------------------------------------------------------- main loop
def run(args):
    cfg = json.load(open(args.calib))
    rect = Rectifier(cfg)
    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened(): raise SystemExit(f"cannot open {args.source}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    is_file = not isinstance(src, int) and os.path.exists(str(src))
    os.makedirs(args.out, exist_ok=True)
    belt = BeltSpeed(); det = Detector(cfg); trk = Tracker(cfg, rect.L)
    writer = None; log = []; t_prev = None; k = 0; t0 = time.time(); lat = deque(maxlen=30)
    while True:
        ok, frame = cap.read()
        if not ok: break
        # time base: video timestamps for files, wall clock for live cameras (robust to dropped frames)
        t = k / fps_src if is_file else time.time() - t0
        dt = (t - t_prev) if t_prev is not None else 1 / fps_src
        tick = time.time()
        rect_img = rect.warp(frame)
        dets, fg = det.detect(rect_img)
        gray = cv2.cvtColor(rect_img, cv2.COLOR_BGR2GRAY)
        belt.update(gray, dt, fg)
        trk.update(dets, belt.dx_cm, t, belt.v)
        lat.append(time.time() - tick)
        fps_proc = 1.0 / (np.mean(lat) + 1e-9)
        log.append((round(t, 3), round(max(belt.v, 0.0), 3), trk.count))
        vis = draw(frame, rect, rect_img, fg, trk, belt, cfg["count_line_cm"], fps_proc, t)
        if args.out and not args.no_video:
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(args.out, "_annotated_raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps_src, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if args.show:
            cv2.imshow("conveyor", vis)
            if cv2.waitKey(1) & 0xFF == 27: break
        if args.snap and k in args.snap: cv2.imwrite(os.path.join(args.out, f"annotated_frame_{k:04d}.jpg"), vis)
        t_prev = t; k += 1
    cap.release()
    if writer: writer.release()
    with open(os.path.join(args.out, "belt_log.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["time_s", "belt_speed_cm_s", "objects_passed"]); w.writerows(log)
    summ = dict(frames=k, objects_passed=trk.count, events=trk.events,
                avg_processing_fps=round(k / max(time.time() - t0, 1e-6), 1),
                mean_latency_ms=round(1000 * float(np.mean(lat)), 1) if lat else None)
    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    raw = os.path.join(args.out, "_annotated_raw.mp4")
    if writer and os.path.exists(raw):
        import shutil, subprocess
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-crf", "24", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", os.path.join(args.out, "annotated_output.mp4")], check=True)
            os.remove(raw)
    print(f"done: {k} frames | objects passed = {trk.count} | {summ['avg_processing_fps']} fps | latency {summ['mean_latency_ms']} ms/frame")
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Real-time conveyor counter")
    ap.add_argument("--source", default="data/conveyor_demo.mp4", help="video file, RTSP url, or camera index")
    ap.add_argument("--calib", default="data/calibration.json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--show", action="store_true", help="live window (needs a display)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--snap", type=int, nargs="*", default=[], help="frame numbers to save as jpg")
    run(ap.parse_args())
