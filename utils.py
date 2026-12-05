"""Shared utility functions."""

import os
import csv
import glob
import cv2
from config import Config

ID_COLORS = {"known": (80, 200, 60), "unknown": (60, 60, 230), "no-face": (0, 190, 255)}


def resize_keep_aspect(frame, width=640):
    h, w = frame.shape[:2]
    r = width / w
    return cv2.resize(frame, (width, int(h * r)), interpolation=cv2.INTER_LINEAR)


def compute_iou(a, b):
    """IoU of two (x1,y1,x2,y2) boxes."""
    xi1, yi1 = max(a[0], b[0]), max(a[1], b[1])
    xi2, yi2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def id_kind(ident):
    if ident in (None, "", "no-face"):
        return "no-face"
    return "unknown" if ident == "unknown" else "known"


def log_detection(det):
    return (f"[{det.get('class_name', '?')}] conf={det.get('confidence', 0):.2f} "
            f"dist={det.get('distance', '?')} id={det.get('identity', '-')} "
            f"score={det.get('match_score', 0):.2f}")


def draw_overlay(frame, dets, stream_fps=None, infer_fps=None):
    """Draw detections on a frame: people coloured by identity, other objects thin grey."""
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        if d["class_name"] != "person":
            cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)
            cv2.putText(frame, d["class_name"], (x1 + 3, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (220, 220, 220), 1, cv2.LINE_AA)
            continue
        ident = d.get("identity")
        kind = id_kind(ident)
        c = ID_COLORS[kind]
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
        if d.get("face_bbox"):
            fx1, fy1, fx2, fy2 = d["face_bbox"]
            cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), c, 1)
        label = {"known": f"{ident} {d.get('match_score', 0):.2f}",
                 "unknown": "UNKNOWN", "no-face": "person"}[kind]
        if d.get("delivery"):
            label += "  [delivery?]"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(y1, th + 8)
        cv2.rectangle(frame, (x1, ty - th - 8), (x1 + tw + 8, ty), c, -1)
        cv2.putText(frame, label, (x1 + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return frame


def save_visit_images(frame, dets, det, event_id):
    """Save annotated snapshot + face crop. Returns (snapshot_name, face_name or '')."""
    os.makedirs(Config.SNAPSHOT_DIR, exist_ok=True)
    snap = f"visit_{event_id}.jpg"
    cv2.imwrite(os.path.join(Config.SNAPSHOT_DIR, snap), draw_overlay(frame.copy(), dets),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    H, W = frame.shape[:2]
    if det.get("face_bbox"):
        x1, y1, x2, y2 = det["face_bbox"]
        p = int(0.35 * (x2 - x1))
        x1, y1, x2, y2 = max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p)
    else:                                       # no face: use the top of the person box
        x1, y1, x2, y2 = det["bbox"]
        y2 = y1 + max(20, int(0.4 * (y2 - y1)))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return snap, ""
    s = 200 / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    face = f"face_{event_id}.jpg"
    cv2.imwrite(os.path.join(Config.SNAPSHOT_DIR, face), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return snap, face


CSV_FIELDS = ["id", "time", "kind", "identity", "score", "delivery",
              "distance", "confidence", "latency_ms", "snapshot", "face"]


def append_visit_csv(ev, path=None):
    """Proposal deliverable: timestamp, classification, saved image (one row per visit event)."""
    path = path or Config.EVENT_CSV
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(ev)


def load_visit_history(n=100, path=None):
    path = path or Config.EVENT_CSV
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                r["score"] = float(r.get("score") or 0)
                r["latency_ms"] = float(r.get("latency_ms") or 0)
                r["confidence"] = float(r.get("confidence") or 0)
                r["delivery"] = r.get("delivery") == "True"
                out.append(r)
            except ValueError:
                continue
    return out[-n:]


# ---------- board stats (Linux) ----------
_prev_cpu = None


def system_stats():
    global _prev_cpu
    st = {}
    try:
        temps = []
        for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            with open(p) as f:
                v = int(f.read().strip())
                if 0 < v < 150000:
                    temps.append(v / 1000.0)
        st["cpu_temp"] = round(max(temps), 1) if temps else None
    except Exception:
        st["cpu_temp"] = None
    try:
        with open("/proc/stat") as f:
            vals = [int(x) for x in f.readline().split()[1:]]
        idle, total = vals[3] + vals[4], sum(vals)
        if _prev_cpu:
            di, dt = idle - _prev_cpu[0], total - _prev_cpu[1]
            st["cpu_pct"] = round(100 * (1 - di / dt), 0) if dt else None
        _prev_cpu = (idle, total)
    except Exception:
        st["cpu_pct"] = None
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":")
                mem[k] = int(v.split()[0])
        st["mem_pct"] = round(100 * (1 - mem["MemAvailable"] / mem["MemTotal"]), 0)
    except Exception:
        st["mem_pct"] = None
    return st
