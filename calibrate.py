#!/usr/bin/env python3
"""Click the 4 corners of the belt surface (top-left, top-right, bottom-right, bottom-left, in that order,
 'top-left' = upstream corner on the far side) in one frame. Writes calibration.json for conveyor_counter.py.
 Usage: python calibrate.py --source video.mp4 --length-cm 200 --width-cm 72 --out my_calib.json"""
import argparse, json, cv2
ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True); ap.add_argument("--length-cm", type=float, required=True)
ap.add_argument("--width-cm", type=float, required=True); ap.add_argument("--count-line-cm", type=float, default=None)
ap.add_argument("--out", default="my_calib.json"); a = ap.parse_args()
cap = cv2.VideoCapture(a.source); ok, frame = cap.read(); assert ok, "cannot read source"
pts = []
def click(e, x, y, *_):
    if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
        pts.append([x, y]); cv2.circle(frame, (x, y), 5, (0, 255, 255), -1); cv2.imshow("calibrate", frame)
cv2.imshow("calibrate", frame); cv2.setMouseCallback("calibrate", click)
while len(pts) < 4 and cv2.waitKey(50) != 27: pass
json.dump(dict(calib_points_px=pts, belt_length_cm=a.length_cm, belt_width_cm=a.width_cm,
               count_line_cm=a.count_line_cm or 0.6 * a.length_cm), open(a.out, "w"), indent=2)
print("saved", a.out)
