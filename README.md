# Community Garden Plot Monitor

Allotment plot analytics from one fixed camera: which plots get visited
and worked, how much of each plot is green, plot utilisation, and a PLOT
NEGLECTED flag for a plot nobody visits that is also low on green. This
is facility-use analytics — visible activity and visible green only,
never crop health, yield or who owns a plot.

## What it does

- **Detection** — YOLOv8n via OpenCV DNN (`yolov8n.onnx` shipped in this
  package, no torch/ultralytics at run time), every 3rd frame, COCO
  person class, confidence `--conf` (default 0.25). Whole-frame
  detection with duplicate/split-box suppression.
- **Zones** — PLOT A, PLOT B and PLOT C polygons in the 1280×720 working
  frame fitted to the demo footage (three allotment sections across the
  frame). Redraw `ZONES` for your own garden/camera. A gardener belongs
  to the plot containing the centre of their box.
- **Green coverage** per plot every detection round: percent of the plot
  polygon that is green vegetation (HSV hue 30–95, saturation ≥ 25;
  tuned on the demo footage, where foliage is desaturated). Per-plot
  count, peak, busy time, utilisation, person-seconds and visits
  (entries by confirmed people).
- **PLOT NEGLECTED** when, after `--capacity` seconds of watching
  (default 20), a plot still has zero visits AND its mean green coverage
  is below `--crowded-count` percent (default 30), sustained
  `--flag-seconds` (3 s). A brief flicker (≤ 1.5 s) does not reset a
  flag streak.
- **Re-identification** — every person gets an OSNet-AIN
  re-identification embedding (`osnet_ain_x1_0_msmt17.onnx` shipped in
  this package; Zhou et al., MIT licence). Signatures are kept for the
  whole run, so a gardener who leaves and re-enters (or whose track
  fragments) is matched back to their original Person ID instead of
  being counted again. Display IDs are handed out only on confirmation,
  in order — Person 1, 2, 3, … with no jumps. UNIQUE PEOPLE is shown
  separately from track segments.
- Live board, timestamped event log, per-round confirmed-ID log and an
  end-of-run summary.

## Run it (Windows CMD)

```
pip install -r requirements.txt
python community_garden_plot_monitor.py --source pick
python community_garden_plot_monitor.py
python community_garden_plot_monitor.py --source 0
python community_garden_plot_monitor.py --source clip.mp4 --loop --out demo.mp4
python community_garden_plot_monitor.py --simulate --duration 31 --out sim.mp4
```

No arguments (or `--source pick`) opens a file picker. Press Q to quit.
Outputs: `output.mp4` plus `_events.log`, `_summary.txt` and
`_id_log.txt` alongside it.

## Demo — honest note

The demo video is this code running in **real mode** on fresh
free-licence community-garden footage (10.8 s clip looped to 30 s, 900
frames, 300 detection rounds): 533 person detections, **2 unique people
(Person 1–2, IDs stable across both loop wraps, 4 re-entries
recognised, no recounts)**, peak 2 gardeners, longest plot dwell 10.7 s
(Person 1 in PLOT B); mean green coverage PLOT A 36.3%, PLOT B 18.5%,
PLOT C 34.6%. PLOT NEGLECTED did not fire on the real footage — PLOT C
had zero visits but its mean green (34.6%) stayed above the 30%
threshold, so it correctly stayed unflagged. The flag was verified
instead in simulation mode (rendered plots, same pipeline, colour-blob
detection on the rendered pixels, no ground-truth peeking): PLOT C
unvisited and bare → PLOT NEGLECTED ×1, visited plots unflagged. The
simulation is an internal logic check only, never the demo.

## Honest limits

- Visible activity/green, not crop health: green coverage counts weeds
  and background trees in the polygon the same as crops, and a plot can
  be well kept yet mostly soil in shot.
- A visit means a confirmed person stood in the plot zone; it does not
  prove work was done, and gardeners hidden behind tall plants are
  missed.
- Unique people come from OSNet appearance re-identification, not face
  recognition: two people in very similar clothes can still merge into
  one identity, and a big lighting/pose change can split one person into
  two.
- Zone assignment is by box centre in image space; if the camera moves,
  fixed plots no longer sit on the real beds.
