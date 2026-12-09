# Real-time conveyor belt counter (CCTV)

Gives 3 live numbers from one camera: **objects passed**, **speed of each object**, **speed of the belt** (cm/s).
Pure OpenCV/NumPy/SciPy, no trained model, ~30 fps on a single CPU core (incl. drawing/video writing).

## Run
```bash
pip install -r requirements.txt
python generate_test_video.py                 # makes data/conveyor_demo.mp4 + ground truth (about 2 min on 1 core)
python conveyor_counter.py --snap 700         # processes the video -> results/
python evaluate.py                            # accuracy vs ground truth
python conveyor_counter.py --source 0 --calib my_calib.json --show   # live webcam / RTSP url also works
python calibrate.py --source myvideo.mp4 --length-cm 200 --width-cm 72   # calibrate on your own belt
```
Outputs in `results/`: `annotated_output.mp4` (the demo video), `belt_log.csv` (time, belt speed, count),
`summary.json` (every count event with object speed), `evaluation_report.txt`.

## Results (synthetic ground truth, 68 s, 26 objects, 7 touching, 4.5 s full stop, light flash + dip)
| Test scene | Count true / system | Belt speed MAE | Object speed MAE |
|---|---|---|---|
| main demo (seed 7) | 26 / 26 | 0.31 cm/s | 0.50 cm/s |
| unseen scene (seed 3) | 25 / 25 | 0.30 cm/s | 0.49 cm/s |
| unseen scene (seed 11) | 26 / 26 | 0.32 cm/s | 0.42 cm/s |

Stop detection: 100 % of stopped frames flagged STOPPED, 0.1 % false alarms while moving.

## Limitations (honest)
* Test video is **synthetic**; I have not validated on a real factory feed. Thresholds (brightness ratio, colour
  distance, 23 cm split length) were tuned on this kind of scene and need re-tuning on real objects.
* Objects **darker than the belt** (e.g. black boxes on a dark belt) are not detected. A background-subtraction or
  learned detector (YOLO) would be the next step.
* Touching objects with **no visible seam** and of unknown size are split by a size prior -> can be wrong.
* Speeds assume flat objects on the belt plane; tall objects are shifted by perspective (error grows with height).
* The count line must be crossed in the belt direction (left to right); reverse belts are not handled.
* Camera must stay fixed after calibration.

## Files
generate_test_video.py, conveyor_counter.py, evaluate.py, calibrate.py, data/ (video, calibration, ground truth),
results/, sample_frames/, PLAN_OF_ACTION.md
