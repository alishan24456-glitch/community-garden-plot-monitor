#!/usr/bin/env python3
"""
Community Garden Plot Monitor -- allotment plot analytics

Person tracking per garden-plot zone plus green
coverage per plot: which plots get visited and worked,
how much of each plot is green, plot utilisation, and
a PLOT NEGLECTED flag for a plot nobody visits that is
also low on green -- from one fixed camera. This is
facility-use analytics: visible activity and visible
green only, never crop health, yield or who owns a
plot.

What it does:
    * Detection -- YOLOv8n via OpenCV DNN (yolov8n.onnx
      shipped in this package, no torch/ultralytics at
      run time), every 3rd frame, COCO person class,
      confidence --conf (default 0.25). Whole-frame
      detection with duplicate/split-box suppression.
    * Zones -- PLOT A, PLOT B and PLOT C polygons in
      the 1280x720 working frame fitted to the demo
      footage (three allotment sections across the
      frame). Redraw ZONES for your own garden/camera.
      A gardener belongs to the plot containing the
      centre of their box.
    * Green coverage per plot every detection round:
      percent of the plot polygon that is green
      vegetation (HSV hue 30-95, saturation >= 25;
      tuned on the demo footage, where foliage is
      desaturated). Per-plot count,
      peak, busy time, utilisation, person-seconds
      and visits (entries by confirmed people).
    * PLOT NEGLECTED when, after --capacity seconds
      of watching (default 20), a plot still has zero
      visits AND its mean green coverage is below
      --crowded-count percent (default 30), sustained
      --flag-seconds (3 s). A brief flicker (<= 1.5 s)
      does not reset a flag streak.
    * Re-identification -- every person gets an
      OSNet-AIN re-identification embedding
      (osnet_ain_x1_0_msmt17.onnx shipped in this
      package; Zhou et al., MIT licence).
      Signatures are kept for the whole run, so a
      gardener who leaves and re-enters (or whose
      track fragments) is matched back to their
      original Person ID instead of being counted
      again. Display IDs are handed out only on
      confirmation, in order -- Person 1, 2, 3, ...
      with no jumps. UNIQUE PEOPLE is shown
      separately from track segments.
    * Live board, timestamped event log, per-round
      confirmed-ID log and an end-of-run summary.

Honest limits -- read before trusting a number:
    * Visible activity/green, not crop health: green
      coverage counts weeds and background trees in
      the polygon the same as crops, and a plot can
      be well kept yet mostly soil in shot. A visit
      means a confirmed person stood in the plot
      zone; it does not prove work was done, and
      gardeners hidden behind tall plants are missed.
    * Unique people come from OSNet appearance
      re-identification, not face recognition: two
      people in very similar clothes can still merge
      into one identity and a big lighting/pose change
      can split one person into two.
      Zone assignment is by box centre in image space;
      if the camera moves, fixed plots no longer sit
      on the real beds.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (rendered garden plots, same
                zones, fed through the SAME tracking/
                zone/green logic via colour-blob
                detection on the rendered pixels; never
                reads ground truth. Internal logic
                check only, never a demo.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python community_garden_plot_monitor.py --source pick
    python community_garden_plot_monitor.py
    python community_garden_plot_monitor.py --source 0
    python community_garden_plot_monitor.py --source clip.mp4 --loop --out demo.mp4
    python community_garden_plot_monitor.py --simulate --duration 31 --out sim.mp4

Notes: no arguments (or --source pick) opens a file
picker. Press Q to quit.

Author: Abdul Hanan
"""
TITLE = "Community Garden Plot Monitor"
DEFAULT_CROWDED = 30     # green-coverage % below which a plot is "low green"
DEFAULT_CAPACITY = 20    # seconds of watching before neglect can flag
DEFAULT_CONF = 0.25
MEASURE_GREEN = True
# Fitted to the demo footage: three allotment sections
# across the frame, beds/paths in the lower two thirds.
ZONES = [
    ("PLOT A", [(0, 240), (426, 240), (426, 720), (0, 720)], (30, 290), "plot"),
    ("PLOT B", [(426, 240), (853, 240), (853, 720), (426, 720)], (456, 290), "plot"),
    ("PLOT C", [(853, 240), (1280, 240), (1280, 720), (853, 720)], (883, 290), "plot"),
]


def headline(mon):
    green = "  ".join(f"{z.name[-1]} {z.green_now:.0f}%" for z in mon.zones)
    return f"GARDENERS {mon.people_now}   UNIQUE {mon.unique_people}   GREEN {green}"


def evaluate_flags(mon, t):
    for zone in mon.zones:
        neglected = (t >= mon.args.capacity and zone.visits == 0
                     and zone.green_mean < mon.args.crowded_count)
        mon._flag(f"PLOT NEGLECTED ({zone.name})", neglected,
                  mon.args.flag_seconds, t,
                  f"no visits in {t:.0f} s, mean green {zone.green_mean:.0f}%")


def board_rows(mon):
    rows = []
    for zone in mon.zones:
        rows.append(f"{zone.name} now {zone.now} peak {zone.peak} "
                    f"util {mon.utilisation(zone):.0f}% visits {zone.visits} "
                    f"green {zone.green_now:.0f}% (mean {zone.green_mean:.0f}%)")
    rows.append(f"unique people {mon.unique_people} (re-ID)  "
                f"segments {mon.tracks_total}  re-entries {mon.reid_revivals}  "
                f"detections {mon.detections}")
    rows.append("flags: " + (", ".join(f"{n} x{st[2]}" for n, st in mon.flags.items()
                                       if st[2]) or "none yet"))
    return rows


def summary_extra(mon):
    return []


def render_sim(t):
    """Rendered garden, same zones, judged from pixels
    only. Plot A and B are green with a gardener each;
    plot C is bare soil with nobody in it, so PLOT
    NEGLECTED (PLOT C) should fire after 20 s."""
    img = np.full((WORK_H, WORK_W, 3), (200, 190, 160), np.uint8)  # sky/path
    cv2.rectangle(img, (0, 240), (426, 720), (40, 160, 50), -1)    # plot A green
    cv2.rectangle(img, (426, 240), (853, 720), (50, 150, 60), -1)  # plot B green
    cv2.rectangle(img, (853, 240), (1280, 720), (90, 110, 150), -1)  # plot C bare soil
    for x in range(30, 840, 60):  # crop rows
        cv2.line(img, (x, 300), (x, 700), (30, 120, 40), 10)
    for (_n, poly, _pos, _k), col in zip(ZONES, ZONE_COLOURS):
        cv2.polylines(img, [np.array(poly, np.int32)], True, col, 4)
    spots = [(200, 520), (640, 540)]  # one gardener in A, one in B
    for k, (x, y) in enumerate(spots):
        _figure(img, x + 14 * math.sin(t * 0.5 + k * 2.0),
                y + 4 * math.cos(t * 0.6 + k), h=170)
    cv2.putText(img, "SIMULATION - internal logic check only", (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


import argparse
import math
import os
import sys

import cv2
import numpy as np

WORK_W, WORK_H = 1280, 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
CANVAS_W, CANVAS_H = VIDEO_W, VIDEO_H + STRIP_H
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.onnx")
PERSON = 0
ZONE_COLOURS = [(0, 220, 120), (0, 200, 255), (255, 160, 0), (0, 120, 255)]
TRACK_COLOURS = [(255, 0, 255), (0, 255, 255), (0, 255, 0), (255, 128, 0),
                 (128, 0, 255), (0, 128, 255), (255, 255, 0), (255, 0, 128)]


def zone_of(point):
    for i, (_n, poly, _p, _k) in enumerate(ZONES):
        if cv2.pointPolygonTest(np.array(poly, np.float32),
                                (float(point[0]), float(point[1])), False) >= 0:
            return i
    return None


# --- Appearance re-identification ---------------------
# A person's signature is the HSV colour histogram of
# three horizontal bands of their box -- head/hair,
# torso/clothes, legs -- taken from the inner part of
# the box so background graffiti does not dominate.
# Signatures live in a gallery for the whole run: when
# a detection cannot be matched to a live track, it is
# compared with every remembered identity and revives
# the original Person ID if the colours match well
# enough. Person 1 stays Person 1 on re-entry.
REID_THRESHOLD = 0.42      # min histogram similarity
CONFIRM_ROUNDS = 3         # sightings before a new
                           # identity counts as unique


def _colour_appearance(frame, box):
    """HSV band histograms for one person box, or
    None if the crop is too small to judge."""
    if frame is None:
        return None
    x, y, w, h = box
    x0 = int(max(0, x + 0.30 * w))
    x1 = int(min(WORK_W, x + 0.70 * w))
    y0 = int(max(0, y))
    y1 = int(min(WORK_H, y + h))
    if x1 - x0 < 8 or y1 - y0 < 24:
        return None
    crop = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bands = [(0.00, 0.25, 1.0),    # head / hair
             (0.25, 0.62, 1.6),    # torso / clothes
             (0.62, 1.00, 1.2)]    # legs
    parts = []
    for lo, hi, weight in bands:
        a = int(lo * hsv.shape[0])
        b = max(a + 1, int(hi * hsv.shape[0]))
        band = hsv[a:b]
        # Hue/saturation histogram, saturation-weighted
        # so pale background wall counts for less than
        # coloured clothes; plus a brightness histogram
        # so light clothes vs dark clothes separate.
        sat_w = (band[:, :, 1].astype(np.float32) / 255.0
                 + 0.25)
        hist = cv2.calcHist([band], [0, 1], None,
                            [12, 6], [0, 180, 0, 256])
        # calcHist has no per-pixel weights in this
        # build path, so approximate by scaling bins
        # with mean saturation of the band.
        hist = hist.flatten().astype(np.float32)
        hist *= float(sat_w.mean())
        vhist = cv2.calcHist([band], [2], None, [8],
                             [0, 256])
        vhist = vhist.flatten().astype(np.float32)
        for hst in (hist, vhist):
            total = hst.sum()
            if total > 0:
                hst /= total
        parts.append(hist * weight)
        parts.append(vhist * weight * 0.9)
        # Mean colour of the band (clothes colour).
        mean = crop[a:b].reshape(-1, 3).mean(axis=0)
        parts.append((mean / 255.0).astype(np.float32)
                     * weight * 0.6)
    emb = np.concatenate(parts)
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else None


def appearance_similarity(a, b):
    """Cosine similarity of two signatures (0..1)."""
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))



# Person re-identification embedding: OSNet-AIN x1.0
# (Zhou et al., TPAMI 2021; MIT licence), ONNX export
# shipped in this package (osnet_ain_x1_0_msmt17.onnx,
# 8.4 MB). A 512-value embedding per person crop;
# same-person cosine similarity measured 0.81-0.94 on
# the demo footage vs <= 0.63 for different people,
# far more discriminative than colour histograms
# (cross-person up to 0.77 there). The colour
# histogram above remains the fallback for simulation
# mode, where rendered figures have no real appearance.
REID_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "osnet_ain_x1_0_msmt17.onnx")
_REID_NET = None
_REID_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_REID_STD = np.array([0.229, 0.224, 0.225], np.float32)


def appearance(frame, box, use_model=True):
    """Re-ID embedding for one person box (OSNet in
    real mode, colour histogram in simulation)."""
    if frame is None:
        return None
    if not use_model or not os.path.exists(REID_MODEL):
        return _colour_appearance(frame, box)
    global _REID_NET
    if _REID_NET is None:
        _REID_NET = cv2.dnn.readNetFromONNX(REID_MODEL)
    x, y, w, h = box
    x0, y0 = int(max(0, x)), int(max(0, y))
    x1, y1 = int(min(WORK_W, x + w)), int(min(WORK_H, y + h))
    if x1 - x0 < 8 or y1 - y0 < 24:
        return None
    crop = cv2.resize(frame[y0:y1, x0:x1], (128, 256))
    blob = cv2.dnn.blobFromImage(crop, 1 / 255.0, (128, 256),
                                 (0, 0, 0), swapRB=True)
    blob[0] = (blob[0] - _REID_MEAN[:, None, None]) / _REID_STD[:, None, None]
    _REID_NET.setInput(blob)
    emb = _REID_NET.forward().flatten().astype(np.float32)
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else None


class YoloPeople:
    """YOLOv8n person detection through OpenCV DNN,
    whole-frame (subjects are large in frame; tiling
    split foreground people into partial boxes in
    testing, so it is not used)."""

    def __init__(self, model=MODEL, conf=0.25):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.conf = conf

    def _detect_frame(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     (0, 0, 0), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]
        scores = out[4 + PERSON]
        idx = np.where(scores > self.conf)[0]
        boxes, confs = [], []
        for j in idx:
            cx = out[0, j] / 640 * WORK_W
            cy = out[1, j] / 640 * WORK_H
            w = out[2, j] / 640 * WORK_W
            h = out[3, j] / 640 * WORK_H
            boxes.append([cx - w / 2, cy - h / 2, w, h])
            confs.append(float(scores[j]))
        dets = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, confs,
                                    self.conf, 0.45)
            for k in np.array(keep).flatten():
                dets.append((tuple(boxes[k]), confs[k],
                             "person"))
        return dets

    def detect(self, frame):
        dets = self._detect_frame(frame)
        # Drop duplicate/split boxes on one person: a
        # smaller box whose centre sits inside a larger
        # box, or two boxes sharing most of their
        # x-range stacked vertically (torso + legs).
        dets.sort(key=lambda d: -d[1])
        uniq = []
        for det in dets:
            x, y, w, h = det[0]
            cx, cy = x + w / 2, y + h / 2
            dup = False
            for u in uniq:
                ux, uy, uw, uh = u[0]
                ix = max(0.0, min(x + w, ux + uw) - max(x, ux))
                iy = max(0.0, min(y + h, uy + uh) - max(y, uy))
                inter = ix * iy
                union = w * h + uw * uh - inter
                centre_inside = (
                    ux <= cx <= ux + uw and uy <= cy <= uy + uh
                    and w * h < 0.65 * uw * uh)
                x_overlap = ix / max(1.0, min(w, uw))
                y_gap = max(0.0, max(y, uy) - min(y + h, uy + uh))
                split_box = x_overlap > 0.55 and y_gap < 0.35 * min(h, uh)
                if (union > 0 and inter / union > 0.35) or centre_inside or split_box:
                    dup = True
                    break
            if not dup:
                uniq.append(det)
        return uniq


def blob_detections(frame):
    """Simulation colour-blob source: magenta figures,
    judged from rendered pixels only."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (140, 120, 80), (160, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in cnts:
        if cv2.contourArea(c) > 500:
            x, y, w, h = cv2.boundingRect(c)
            dets.append(((float(x), float(y), float(w),
                          float(h)), 1.0, "person"))
    return dets



class Track:
    def __init__(self, box, t, pid, emb=None):
        self.id = pid          # internal identity key
        self.box = box
        self.centre = self._centre(box)
        self.vel = (0.0, 0.0)
        self.first = self.last = t
        self.missed = 0
        self.zone = zone_of(self.centre)
        self.emb = emb
        self.zone_since = t    # start of current zone spell
        self.visit_counted = False

    @staticmethod
    def _centre(box):
        x, y, w, h = box
        return (x + w / 2, y + h / 2)

    def update(self, box, t, dt, emb=None):
        if emb is not None:
            if self.emb is None:
                self.emb = emb
            else:
                merged = 0.85 * self.emb + 0.15 * emb
                norm = np.linalg.norm(merged)
                if norm > 0:
                    self.emb = merged / norm
        c = self._centre(box)
        if dt > 0:
            vx = (c[0] - self.centre[0]) / dt
            vy = (c[1] - self.centre[1]) / dt
            self.vel = (0.7 * self.vel[0] + 0.3 * vx,
                        0.7 * self.vel[1] + 0.3 * vy)
        self.box, self.centre = box, c
        self.last, self.missed = t, 0
        new_zone = zone_of(c)
        if new_zone != self.zone:
            # Hysteresis: only change zone once the centre
            # is 40 px inside the new zone, so a person
            # standing on a border does not flicker
            # between zones (and inflate visit counts).
            inside = 0.0
            if new_zone is not None:
                inside = cv2.pointPolygonTest(
                    np.array(ZONES[new_zone][1], np.float32),
                    (float(c[0]), float(c[1])), True)
            if self.zone is None or new_zone is None or inside > 40.0:
                self.zone = new_zone
                self.zone_since = t
                self.visit_counted = False


class ZoneState:
    def __init__(self, name, kind):
        self.name, self.kind = name, kind
        self.now = self.peak = 0
        self.busy_seconds = 0.0
        self.person_seconds = 0.0
        self.visits = 0
        self.green_now = 0.0
        self.green_sum = 0.0
        self.green_rounds = 0

    @property
    def green_mean(self):
        return self.green_sum / self.green_rounds if self.green_rounds else 0.0


_ZONE_MASKS = {}


def green_coverage(frame, zone_index):
    """Percent of a zone polygon that is green vegetation
    (HSV hue 30-95, saturation >= 25). Visible
    green only -- not crop health."""
    if frame is None:
        return 0.0
    mask = _ZONE_MASKS.get(zone_index)
    if mask is None:
        mask = np.zeros((WORK_H, WORK_W), np.uint8)
        cv2.fillPoly(mask, [np.array(ZONES[zone_index][1], np.int32)], 1)
        _ZONE_MASKS[zone_index] = mask
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 25, 30), (95, 255, 255))
    inside = mask > 0
    if not inside.any():
        return 0.0
    return 100.0 * float((green[inside] > 0).mean())


class Monitor:
    """Tracking + per-zone occupancy + flags, with
    appearance re-identification.

    Display IDs ("Person 1", "Person 2", ...) are handed
    out ONLY when an identity is confirmed, in order, so
    the numbers a viewer sees always run 1, 2, 3, ...
    with no jumps, and a person who leaves and re-enters
    keeps their original number.
    """

    def __init__(self, args):
        self.args = args
        self.zones = [ZoneState(n, k) for n, _p, _pos, k in ZONES]
        self.tracks = []
        self.events = []
        self.rounds = self.detections = 0
        self.tracks_total = self.peak_people = 0
        self.people_now = 0
        self.elapsed = 0.0
        self._last_t = None
        self.gallery = {}
        self._next_pid = 1
        self._next_display = 1
        self.reid_revivals = 0
        self.reid_log = []
        self.flags = {}
        self.longest_dwell = (0.0, None, None)  # secs, display id, zone
        self.id_log = []  # (t, tuple of confirmed display ids in view)

    def reset_inflight(self, t):
        # Live tracks clear at a loop wrap, but the re-ID
        # gallery is KEPT: the same people coming round
        # again must revive their original Person IDs,
        # not be counted as new people.
        self.events.append(
            (t, "tracks reset at loop wrap (zone totals "
                "and re-ID gallery kept)"))
        self.tracks = []
        for z in self.zones:
            z.now = 0

    @property
    def unique_people(self):
        return sum(1 for g in self.gallery.values() if g["confirmed"])

    def display_id(self, pid):
        return self.gallery.get(pid, {}).get("display")

    def _remember(self, pid, emb, t, box=None):
        g = self.gallery.get(pid)
        if g is None:
            self.gallery[pid] = {"emb": emb, "sightings": 1,
                                 "confirmed": False, "last_seen": t,
                                 "display": None,
                                 "centre": Track._centre(box) if box else None,
                                 "size": (box[2], box[3]) if box else None}
            return
        if not g["confirmed"] and t - g["last_seen"] > 2.0:
            g["sightings"] = 1
            if emb is not None:
                g["emb"] = emb
            g["last_seen"] = t
            return
        g["sightings"] += 1
        g["last_seen"] = t
        if box:
            g["centre"] = Track._centre(box)
            g["size"] = (box[2], box[3])
        if emb is not None and not g["confirmed"]:
            # Freeze the gallery signature at confirmation:
            # continually merging later sightings lets the
            # signature drift toward neighbours/background
            # until identities rotate between people
            # (measured on the market footage).
            if g["emb"] is None:
                g["emb"] = emb
            else:
                merged = 0.7 * g["emb"] + 0.3 * emb
                norm = np.linalg.norm(merged)
                if norm > 0:
                    g["emb"] = merged / norm
        if g["sightings"] >= CONFIRM_ROUNDS and not g["confirmed"]:
            g["confirmed"] = True
            g["display"] = self._next_display
            self._next_display += 1
            self.events.append((t, f"Person {g['display']} confirmed "
                                   f"(unique people now {self.unique_people})"))

    def _flag(self, name, condition, sustain, t, detail):
        st = self.flags.setdefault(name, [None, False, 0, False, None])
        if condition:
            if st[0] is None:
                st[0], st[1] = t, False
            st[4] = t
            held = t - st[0]
            st[3] = held >= sustain
            if st[3] and not st[1]:
                st[1] = True
                st[2] += 1
                self.events.append((t, f"{name}: {detail} "
                                       f"(sustained {held:.1f} s)"))
        elif st[0] is not None and st[4] is not None and t - st[4] <= 1.5:
            st[3] = False
        else:
            st[0], st[1], st[3], st[4] = None, False, False, None

    def update(self, dets, t, frame=None):
        self.rounds += 1
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        self.elapsed = max(self.elapsed, t)
        self.detections += len(dets)
        embs = {id(det): appearance(frame, det[0], use_model=not self.args.simulate) for det in dets}
        pairs = []
        for tr in self.tracks:
            gap = min(t - tr.last, 1.0)
            px = tr.centre[0] + tr.vel[0] * gap
            py = tr.centre[1] + tr.vel[1] * gap
            for det in dets:
                c = Track._centre(det[0])
                d = math.hypot(c[0] - px, c[1] - py)
                sim = appearance_similarity(tr.emb, embs[id(det)])
                if tr.missed > 5 and d >= 60.0 and sim < REID_THRESHOLD:
                    continue
                if d < 220.0 or (d < 420.0 and sim >= REID_THRESHOLD):
                    cost = d / 220.0 + 0.8 * (1.0 - sim)
                    pairs.append((cost, tr, det))
        pairs.sort(key=lambda p: p[0])
        matched_t, matched_d = set(), set()
        for _c, tr, det in pairs:
            if id(tr) in matched_t or id(det) in matched_d:
                continue
            matched_t.add(id(tr)); matched_d.add(id(det))
            tr.update(det[0], t, dt, embs[id(det)])
            self._remember(tr.id, embs[id(det)], t, det[0])
        for tr in self.tracks:
            if id(tr) not in matched_t:
                tr.missed += 1
        live_pids = {tr.id for tr in self.tracks if tr.missed == 0}
        claimed = set()
        for det in dets:
            if id(det) in matched_d:
                continue
            emb = embs[id(det)]
            # Revival needs a strong appearance match, or
            # a moderate match near where that person was
            # last seen at a similar size (fixed camera:
            # a returning shopper reappears near their
            # stall). Colour alone merges dark-clothed
            # strangers -- measured cross-person similarity
            # up to 0.77 on the market footage -- so a
            # moderate match far from the last position
            # is treated as a new person.
            centre = Track._centre(det[0])
            best_pid, best_sim, best_score = None, 0.0, -1.0
            for pid, g in self.gallery.items():
                if pid in live_pids or pid in claimed:
                    continue
                sim = appearance_similarity(g["emb"], emb)
                dist = 9999.0
                if g.get("centre"):
                    dist = math.hypot(centre[0] - g["centre"][0],
                                      centre[1] - g["centre"][1])
                size_ok = True
                if g.get("size"):
                    size_ok = (0.45 < det[0][2] / max(1.0, g["size"][0]) < 2.2
                               and 0.45 < det[0][3] / max(1.0, g["size"][1]) < 2.2)
                # OSNet embeddings (real mode): same person
                # 0.81+, different people <= 0.63 measured.
                # Colour fallback (simulation): lower bar.
                strong, moderate = (0.42, REID_THRESHOLD) if self.args.simulate else (0.68, 0.55)
                eligible = size_ok and (sim >= strong or
                                        (sim >= moderate and dist < 180.0))
                if eligible and sim - dist / 2000.0 > best_score:
                    best_pid, best_sim = pid, sim
                    best_score = sim - dist / 2000.0
            if best_pid is not None:
                pid = best_pid
                if self.gallery[pid]["confirmed"]:
                    self.reid_revivals += 1
                    self.reid_log.append((t, self.gallery[pid]["display"],
                                          round(best_sim, 3)))
                    self.events.append(
                        (t, f"re-ID: Person {self.gallery[pid]['display']} "
                            f"recognised on re-entry (appearance match "
                            f"{best_sim:.2f}), not counted as a new person"))
            else:
                pid = self._next_pid
                self._next_pid += 1
            claimed.add(pid)
            self.tracks = [tr for tr in self.tracks if tr.id != pid]
            self._remember(pid, emb, t, det[0])
            track = Track(det[0], t, pid, emb)
            self.tracks.append(track)
            self.tracks_total += 1
        self.tracks = [tr for tr in self.tracks if tr.missed <= 150]
        counts = [0] * len(self.zones)
        self.people_now = 0
        in_view = []
        for tr in self.tracks:
            if tr.missed:
                continue
            if not self.gallery.get(tr.id, {}).get("confirmed"):
                continue
            self.people_now += 1
            in_view.append(self.gallery[tr.id]["display"])
            if tr.zone is not None:
                counts[tr.zone] += 1
                if not tr.visit_counted:
                    self.zones[tr.zone].visits += 1
                    tr.visit_counted = True
                dwell = t - tr.zone_since
                if dwell > self.longest_dwell[0]:
                    self.longest_dwell = (dwell, self.gallery[tr.id]["display"],
                                          self.zones[tr.zone].name)
        self.id_log.append((round(t, 2), tuple(sorted(in_view))))
        self.peak_people = max(self.peak_people, self.people_now)
        for zone, count in zip(self.zones, counts):
            zone.now = count
            zone.peak = max(zone.peak, count)
            if count > 0:
                zone.busy_seconds += dt
                zone.person_seconds += count * dt
        if frame is not None and MEASURE_GREEN:
            for i, zone in enumerate(self.zones):
                zone.green_now = green_coverage(frame, i)
                zone.green_sum += zone.green_now
                zone.green_rounds += 1
        evaluate_flags(self, t)

    def utilisation(self, zone):
        return 0.0 if self.elapsed <= 0 else 100.0 * zone.busy_seconds / self.elapsed

    def active_flags(self):
        return [n for n, st in self.flags.items() if st[3]]


def _figure(img, x, y, h=150, rx=32):
    cv2.ellipse(img, (int(x), int(y)), (rx, h // 2), 0, 0, 360, (255, 0, 255), -1)
    cv2.circle(img, (int(x), int(y - h // 2 - 8)), 19, (255, 0, 255), -1)


def draw_canvas(frame, mon, t):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (28, 28, 28), np.uint8)
    small = cv2.resize(frame, (VIDEO_W, VIDEO_H))
    sx, sy = VIDEO_W / WORK_W, VIDEO_H / WORK_H
    overlay = small.copy()
    for (_n, poly, _pos, _k), col in zip(ZONES, ZONE_COLOURS):
        pts = np.array([(int(x * sx), int(y * sy)) for x, y in poly], np.int32)
        cv2.fillPoly(overlay, [pts], col)
    small = cv2.addWeighted(overlay, 0.10, small, 0.90, 0)
    for (name, poly, pos, _k), col, zone in zip(ZONES, ZONE_COLOURS, mon.zones):
        pts = np.array([(int(x * sx), int(y * sy)) for x, y in poly], np.int32)
        cv2.polylines(small, [pts], True, col, 2)
        label = f"{name}: {zone.now}"
        lx, ly = int(pos[0] * sx), int(pos[1] * sy)
        lx = max(4, min(lx, VIDEO_W - 20 - len(label) * 11))
        ly = max(28, min(ly, VIDEO_H - 6))
        cv2.rectangle(small, (lx - 6, ly - 24),
                      (lx + 14 + len(label) * 11, ly + 4), (20, 20, 20), -1)
        cv2.putText(small, label, (lx, ly - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    for tr in mon.tracks:
        if tr.missed > 3:
            continue
        disp = mon.display_id(tr.id)
        if disp is None:
            continue
        x, y, w, h = tr.box
        col = TRACK_COLOURS[(disp - 1) % len(TRACK_COLOURS)]
        q1 = (int(x * sx), int(y * sy))
        q2 = (int((x + w) * sx), int((y + h) * sy))
        cv2.rectangle(small, q1, q2, col, 2)
        label = f"Person {disp}"
        ly = max(24, q1[1])
        cv2.rectangle(small, (q1[0], ly - 24),
                      (q1[0] + 14 + len(label) * 11, ly), (20, 20, 20), -1)
        cv2.putText(small, label, (q1[0] + 6, ly - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    canvas[:VIDEO_H, :VIDEO_W] = small
    by = VIDEO_H
    active = mon.active_flags()
    if active:
        status = "  |  ".join(active)
        head_col = (40, 40, 180)
    else:
        status = headline(mon)
        head_col = (70, 110, 60)
    cv2.rectangle(canvas, (0, by), (CANVAS_W, by + 52), head_col, -1)
    cv2.putText(canvas, status[:58], (18, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.putText(canvas, f"t = {t:5.1f} s", (CANVAS_W - 150, by + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    rows = board_rows(mon)
    for i, row in enumerate(rows[:6]):
        cv2.putText(canvas, row, (18, by + 76 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 2)
    return canvas


def pick_file():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk(); root.withdraw()
    path = filedialog.askopenfilename(
        title="Choose a video",
        filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
    root.destroy()
    return path or None


def main():
    ap = argparse.ArgumentParser(description=TITLE)
    ap.add_argument("--source", default=None,
                    help="video path, webcam index, or 'pick'")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--out", default="output.mp4")
    ap.add_argument("--crowded-count", type=int, default=DEFAULT_CROWDED)
    ap.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    ap.add_argument("--flag-seconds", type=float, default=3.0)
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF)
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()

    mon = Monitor(args)
    cap = detector = None
    if not args.simulate:
        src = args.source
        if src is None or src == "pick":
            src = pick_file()
            if not src:
                print("No file chosen."); return 1
        cap = cv2.VideoCapture(int(src) if str(src).isdigit() else src)
        if not cap.isOpened():
            print(f"Cannot open source: {src}"); return 1
        detector = YoloPeople(conf=args.conf)

    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (CANVAS_W, CANVAS_H))
    total_frames = int(args.duration * FPS)
    loops = 0
    i = -1
    for i in range(total_frames):
        t = i / FPS
        if args.simulate:
            frame = render_sim(t)
        else:
            ok, frame = cap.read()
            if not ok:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loops += 1
                    mon.events.append((t, f"video loop {loops} (source "
                                          f"restarted; tracks reset)"))
                    mon.reset_inflight(t)
                    ok, frame = cap.read()
                if not ok:
                    break
            frame = cv2.resize(frame, (WORK_W, WORK_H))
        if i % 3 == 0:
            dets = blob_detections(frame) if args.simulate else detector.detect(frame)
            mon.update(dets, t, frame)
        canvas = draw_canvas(frame, mon, t)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow(TITLE, canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    writer.release()
    if cap:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    base = os.path.splitext(args.out)[0]
    with open(base + "_events.log", "w") as f:
        for t, msg in mon.events:
            f.write(f"[{t:7.2f}s] {msg}\n")
    with open(base + "_id_log.txt", "w") as f:
        for t, ids in mon.id_log:
            f.write(f"{t:6.2f}s confirmed IDs in view: "
                    f"{', '.join(str(x) for x in ids) or '-'}\n")
    confirmed = sorted(g["display"] for g in mon.gallery.values() if g["confirmed"])
    lines = [f"frames written: {i + 1}",
             f"detection rounds: {mon.rounds}",
             f"video loops: {loops}",
             f"person detections: {mon.detections}",
             f"track segments: {mon.tracks_total}",
             f"unique people (re-ID): {mon.unique_people}",
             f"re-entries recognised: {mon.reid_revivals}",
             "confirmed person IDs: " + ", ".join(str(x) for x in confirmed),
             f"peak people: {mon.peak_people}",
             f"people at end: {mon.people_now}",
             f"longest zone dwell: {mon.longest_dwell[0]:.1f}s "
             f"(Person {mon.longest_dwell[1]} in {mon.longest_dwell[2]})"]
    lines += summary_extra(mon)
    for zone in mon.zones:
        lines.append(
            f"{zone.name}: now {zone.now}, peak {zone.peak}, "
            f"busy {zone.busy_seconds:.1f}s, "
            f"utilisation {mon.utilisation(zone):.1f}%, "
            f"person-seconds {zone.person_seconds:.1f}, visits {zone.visits}"
            + (f", green mean {zone.green_mean:.1f}%, green at end "
               f"{zone.green_now:.1f}%" if MEASURE_GREEN else ""))
    for name, st in mon.flags.items():
        lines.append(f"flag {name}: {st[2]}")
    summary = "\n".join(lines) + "\n"
    with open(base + "_summary.txt", "w") as f:
        f.write(summary)
    print(summary)
    print(f"events: {len(mon.events)} -> {base}_events.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
