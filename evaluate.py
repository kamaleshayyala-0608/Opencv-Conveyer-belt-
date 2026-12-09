#!/usr/bin/env python3
"""Compare system output with the synthetic ground truth (count, belt speed, per-object speed)."""
import json, csv, argparse, numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--gt", default="data/ground_truth.json"); ap.add_argument("--res", default="results")
a = ap.parse_args()
gt = json.load(open(a.gt)); summ = json.load(open(f"{a.res}/summary.json"))
rows = list(csv.DictReader(open(f"{a.res}/belt_log.csv")))
est = np.array([float(r["belt_speed_cm_s"]) for r in rows]); true = np.array(gt["belt_speed_cm_s_per_frame"])
n = min(len(est), len(true)); est, true = est[:n], true[:n]
fps = gt["fps"]; t = np.arange(n) / fps
print("=== 1. COUNT ===")
print(f"ground truth {gt['total_objects_crossed']}  |  system {summ['objects_passed']}  |  error {summ['objects_passed']-gt['total_objects_crossed']:+d}")
print("=== 3. BELT SPEED ===")
err = np.abs(est - true)
print(f"MAE all frames: {err.mean():.2f} cm/s  (median {np.median(err):.2f}, 95th pct {np.percentile(err,95):.2f})")
for name, m in [("steady (v>20)", true > 20), ("slow (0.5<v<=20)", (true > .5) & (true <= 20)), ("stopped (v=0)", true < .05)]:
    if m.any(): print(f"  {name:18s}: MAE {err[m].mean():.2f} cm/s over {m.sum()/fps:.1f}s")
stopped = true < .05; est_stopped = est < 0.8
print(f"  stop detection: {np.mean(est_stopped[stopped])*100:.0f}% of true-stopped frames flagged STOPPED; "
      f"{np.mean(est_stopped[true>3])*100:.1f}% false STOPPED while moving")
print("=== 2. OBJECT SPEED (at count line) ===")
ev = summ["events"]; used = set(); diffs = []; missed = 0
for o in gt["objects"]:
    best = min(((abs(e["t"] - o["t_cross"]), i) for i, e in enumerate(ev) if i not in used), default=None)
    if best and best[0] < 0.7:
        used.add(best[1]); e = ev[best[1]]
        if e["speed_cm_s"] is not None: diffs.append(e["speed_cm_s"] - o["speed_cm_s"])
    else: missed += 1
d = np.array(diffs)
print(f"matched {len(used)}/{len(gt['objects'])} objects | missed {missed} | false events {len(ev)-len(used)}")
if len(d): print(f"speed error: MAE {np.abs(d).mean():.2f} cm/s, bias {d.mean():+.2f}, max {np.abs(d).max():.2f}")
