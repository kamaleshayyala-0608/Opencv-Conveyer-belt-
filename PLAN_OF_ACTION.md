# Plan of action (short)

1. **Set-up** - A moving surface needs ground truth, so I generated a CCTV-like conveyor video (off-angle, noisy,
   960x540) where I know the true count and true speeds. It includes the hard cases from the brief: touching
   objects, uneven spacing, belt slowing and fully stopping, changing light, one object slipping on the belt.
2. **Flatten the view** - 4 clicked belt corners -> homography -> top-down view in centimetres. Speeds come out in
   cm/s and the off-angle camera stops mattering.
3. **Belt speed** - optical flow on the belt's own texture, using only points that are not on objects, median +
   forward/backward check. It does not depend on objects, so it works on an empty belt and detects STOPPED.
4. **Detect objects** - "brighter or more colourful than the belt, in this frame" (belt level re-measured every frame
   -> light changes cancel). Dark seams between boxes stay background so touching boxes separate; if a blob is still
   too long it is cut at a real seam, or by size as a last resort.
5. **Track + count** - Hungarian matching where every track is predicted to move *with the belt*, so slowdowns,
   stops and restarts do not break identities. Duplicate ghost tracks are removed. Each object is counted once
   when its centre crosses a line. Object speed = line fit of position over ~0.6 s.
6. **Measure honestly** - evaluate.py compares against ground truth. I tested on 3 different random scenes.
