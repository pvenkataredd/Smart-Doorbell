"""Shared utility functions."""

import os
import cv2
from datetime import datetime
from config import Config


def save_snapshot(frame, detections, out_dir=None):
    """Save a JPEG + metadata text file of the current frame."""
    out_dir = out_dir or Config.SNAPSHOT_DIR
    os.makedirs(out_dir, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    jpg = os.path.join(out_dir, f"snap_{ts}.jpg")
    cv2.imwrite(jpg, frame)

    txt = jpg.replace(".jpg", ".txt")
    with open(txt, "w") as f:
        for d in detections:
            f.write(
                f"{d.get('class_name', '?')} | "
                f"conf={d.get('confidence', 0):.3f} | "
                f"dist={d.get('distance', '?')} | "
                f"zone={d.get('zone', '?')} | "
                f"bbox={d.get('bbox', ())}\n"
            )
    return jpg


def resize_keep_aspect(frame, width=640):
    h, w = frame.shape[:2]
    r = width / w
    return cv2.resize(frame, (width, int(h * r)), interpolation=cv2.INTER_LINEAR)


def compute_iou(a, b):
    """IoU of two (x1,y1,x2,y2) boxes."""
    xi1 = max(a[0], b[0])
    yi1 = max(a[1], b[1])
    xi2 = min(a[2], b[2])
    yi2 = min(a[3], b[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


def log_detection(det):
    return (
        f"[{det.get('class_name', '?')}] "
        f"conf={det.get('confidence', 0):.2f} "
        f"dist={det.get('distance', '?')} "
        f"zone={det.get('zone', '?')} "
        f"urg={det.get('urgency_score', 0):.1f}"
    )
