#!/usr/bin/env python3
"""
Offline Smart Doorbell (edge, no cloud) - Arduino UNO Q.
Usage: python3 main.py [source]
  source = /dev/videoN for the webcam, or an image/video path for testing

Two loops:
  - stream loop (main thread): camera -> overlay latest detections -> dashboard (smooth video)
  - inference worker (thread): newest frame -> YOLO -> distance -> face ID -> visit logic -> alerts
"""
import os, re, sys, time, shutil, signal, logging, threading
from collections import OrderedDict
from datetime import datetime
import cv2
from config import Config
from inference_pipeline import InferencePipeline
from flash_server import DashboardServer
from visits import VisitManager
from notifier import PhoneNotifier
from utils import (resize_keep_aspect, log_detection, draw_overlay, save_visit_images,
                   append_visit_csv, system_stats)

cv2.setNumThreads(4)
Config.ensure_dirs()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(Config.LOG_FILE), logging.StreamHandler(sys.stdout)],
)
logging.getLogger("werkzeug").setLevel(logging.WARNING)
logger = logging.getLogger("main")

MAX_PENDING_EMBS = 10        # embeddings kept per unknown visitor for "save as known"


def open_source(src):
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    if isinstance(src, int) or str(src).startswith("/dev/video"):
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, True
    return cv2.VideoCapture(src), False


class DoorbellSystem:
    def __init__(self, source):
        self.cfg = Config()
        self.source = source
        self.running = False
        logger.info("=== Offline Smart Doorbell | source=%s ===", source)
        self.cap, self.live = open_source(source)
        if not self.cap.isOpened():
            logger.critical("Cannot open source %s", source)
            sys.exit(1)
        if self.live:
            logger.info("Camera: %dx%d @ %.0f fps", self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                        self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT), self.cap.get(cv2.CAP_PROP_FPS))
        self.pipeline = InferencePipeline()
        self.visits = VisitManager()
        self.dashboard = DashboardServer()
        self.notifier = PhoneNotifier()
        self.dashboard.on_enroll = self._enroll_from_event
        self.dashboard.on_test_notify = self.notifier.send_test
        self.dashboard.on_remove = self._remove_person
        self.dashboard.get_people = (self.pipeline.faces.people if self.pipeline.faces else (lambda: []))
        self._latest = None
        self._lock = threading.Lock()
        self._dets = []
        self.m = {"stream_fps": 0.0, "infer_fps": 0.0, "infer_ms": 0.0, "yolo_ms": 0.0, "face_ms": 0.0}
        self._pending = OrderedDict()           # event_id -> [embeddings] for unknown visitors
        self._unknown_event_of_visit = {}       # visit_id -> event_id
        self._worker_t = None
        signal.signal(signal.SIGINT, self._stop)
        signal.signal(signal.SIGTERM, self._stop)

    def _stop(self, *_):
        self.running = False

    # ---------------- events ----------------
    def _announce(self, frame, dets, det, kind, ms):
        now = datetime.now()
        eid = now.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        snap, face = save_visit_images(frame, dets, det, eid)
        ident = det.get("identity", "")
        ev = {
            "id": eid, "time": now.isoformat(timespec="seconds"), "kind": kind,
            "identity": ident if kind == "known" else ("" if kind == "hidden" else "unknown"),
            "score": round(float(det.get("match_score", 0)), 3),
            "delivery": bool(det.get("delivery")),
            "distance": det.get("distance", ""), "confidence": det.get("confidence", 0),
            "latency_ms": round(ms), "snapshot": snap, "face": face,
        }
        if kind == "unknown" and det.get("embedding") is not None:
            self._pending[eid] = [det["embedding"]]
            self._unknown_event_of_visit[self.visits.visit_id] = eid
            while len(self._pending) > 50:
                self._pending.popitem(last=False)
        append_visit_csv(ev)
        self.dashboard.push_event(ev)
        self.notifier.send(ev)
        logger.info("VISIT %s: %s (%.0f ms) %s", kind.upper(), log_detection(det), ms, snap)

    def _collect_unknown_embeddings(self, dets):
        """While an unknown visitor stays at the door, keep a few more face samples."""
        eid = self._unknown_event_of_visit.get(self.visits.visit_id)
        if not eid or eid not in self._pending or not self.visits.active:
            return
        for d in dets:
            if d.get("fresh") and d.get("identity") == "unknown" and d.get("embedding") is not None:
                if len(self._pending[eid]) < MAX_PENDING_EMBS:
                    self._pending[eid].append(d["embedding"])

    def _enroll_from_event(self, event_id, name):
        if not self.pipeline.faces:
            return False, "Face recognition is off"
        embs = self._pending.get(event_id)
        if not embs:
            return False, "No face sample for this visit (only recent unknown visits can be saved)"
        self.pipeline.faces.add_embeddings(name, embs)
        del self._pending[event_id]
        # keep the face photo alongside the enrollment photos
        src = os.path.join(self.cfg.SNAPSHOT_DIR, f"face_{event_id}.jpg")
        if os.path.exists(src):
            dst_dir = os.path.join(self.cfg.KNOWN_FACES_DIR, re.sub(r"[^A-Za-z0-9_-]", "_", name))
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy(src, os.path.join(dst_dir, f"dashboard_{event_id}.jpg"))
        self.pipeline.reset_tracking()
        self.dashboard.update_event(event_id, kind="known", identity=name, enrolled=True)
        self.dashboard.push_people()
        return True, f"{name} saved with {len(embs)} face sample(s)"

    def _remove_person(self, name):
        if not self.pipeline.faces:
            return False, "Face recognition is off"
        n = self.pipeline.faces.remove_person(name)
        if not n:
            return False, f"{name} is not saved"
        self.pipeline.reset_tracking()
        self.dashboard.push_people()
        return True, f"Removed {name} ({n} face samples). Their photos stay in known_faces/."

    # ---------------- inference worker ----------------
    def _worker(self):
        n, t_win = 0, time.time()
        while self.running:
            with self._lock:
                frame, self._latest = self._latest, None
            if frame is None:
                time.sleep(0.005)
                continue
            t0 = time.time()
            try:
                dets = self.pipeline.process(frame)
            except Exception:
                logger.exception("Inference failed on a frame")
                continue
            ms = (time.time() - t0) * 1000
            self._dets = dets
            a = 0.2                                            # smoothed metrics
            self.m["infer_ms"] = (1 - a) * self.m["infer_ms"] + a * ms
            self.m["yolo_ms"] = (1 - a) * self.m["yolo_ms"] + a * self.pipeline.t_det
            self.m["face_ms"] = (1 - a) * self.m["face_ms"] + a * self.pipeline.t_face
            n += 1
            if n % 20 == 0:
                self.m["infer_fps"] = 20 / (time.time() - t_win); t_win = time.time()
                logger.info("infer %.1f fps | %.0f ms (yolo %.0f, face %.0f) | stream %.0f fps",
                            self.m["infer_fps"], self.m["infer_ms"], self.m["yolo_ms"],
                            self.m["face_ms"], self.m["stream_fps"])

            for det, kind in self.visits.update(dets, time.time()):
                try:
                    self._announce(frame, dets, det, kind, ms)
                except Exception:
                    logger.exception("Failed to log visit")
            self._collect_unknown_embeddings(dets)

    # ---------------- stream loop ----------------
    def run(self):
        self.dashboard.run_background()
        time.sleep(1)
        self.running = True
        self._worker_t = threading.Thread(target=self._worker, daemon=True, name="infer")
        self._worker_t.start()
        logger.info("Dashboard -> http://<board-ip>:%d", self.cfg.FLASK_PORT)
        delay = 1.0 / self.cfg.FPS_TARGET
        fails, n, t_win, t_metrics = 0, 0, time.time(), 0.0
        try:
            while self.running:
                t0 = time.time()
                ok, frame = self.cap.read()
                if not ok:
                    if not self.live:                       # loop files/images
                        self.cap.release()
                        self.cap, _ = open_source(self.source)
                        time.sleep(0.2)
                        continue
                    fails += 1
                    if fails > 30:
                        logger.error("Camera failing, stopping.")
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                if frame.shape[1] != self.cfg.FRAME_WIDTH:
                    frame = resize_keep_aspect(frame, self.cfg.FRAME_WIDTH)
                with self._lock:
                    self._latest = frame

                n += 1
                if n % 30 == 0:
                    self.m["stream_fps"] = 30 / (time.time() - t_win); t_win = time.time()
                self.dashboard.update_frame(draw_overlay(frame.copy(), self._dets))
                if time.time() - t_metrics > 1.0:
                    t_metrics = time.time()
                    m = {k: round(v, 1) for k, v in self.m.items()}
                    m.update(system_stats())
                    m["visit_active"] = self.visits.active
                    self.dashboard.push_metrics(m)

                wait = delay - (time.time() - t0)
                if wait > 0:
                    time.sleep(wait)
        finally:
            self.running = False
            if self._worker_t:
                self._worker_t.join(timeout=2)
            self.cap.release()
            logger.info("Stopped.")
            logging.shutdown()
            os._exit(0)      # skip C++ thread teardown that caused 'terminate called...' on Ctrl+C


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else Config.CAMERA_SOURCE
    DoorbellSystem(src).run()
