#!/usr/bin/env python3
"""
Offline Smart Doorbell (edge, no cloud).
Usage: python3 main.py [source]
  source = image/video path (default photo.jpg) or /dev/videoN for the webcam
"""
import cv2, sys, time, signal, logging
from config import Config
from inference_pipeline import InferencePipeline
from flash_server import DashboardServer
from utils import save_snapshot, resize_keep_aspect, log_detection

Config.ensure_dirs()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(Config.LOG_FILE), logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("main")


def open_source(src):
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    if isinstance(src, int) or str(src).startswith("/dev/video"):
        return cv2.VideoCapture(src, cv2.CAP_V4L2), True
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
        self.pipeline = InferencePipeline()
        self.dashboard = DashboardServer()
        self._last_evt = 0.0
        self._lat = []
        signal.signal(signal.SIGINT, self._stop)
        signal.signal(signal.SIGTERM, self._stop)

    def _stop(self, *_):
        self.running = False

    def run(self):
        self.dashboard.run_background()
        time.sleep(1)
        self.running = True
        logger.info("Dashboard -> http://<board-ip>:%d", self.cfg.FLASK_PORT)
        delay = 1.0 / self.cfg.FPS_TARGET
        fails, n = 0, 0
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
            frame = resize_keep_aspect(frame, self.cfg.FRAME_WIDTH)

            annotated, alerts, all_dets, fps = self.pipeline.process(frame)
            lat = (time.time() - t0) * 1000
            self._lat.append(lat)
            n += 1
            if n % 20 == 0:
                logger.info("frames=%d avg_latency=%.0f ms fps=%.1f",
                            n, sum(self._lat[-20:]) / 20, fps)

            if alerts and time.time() - self._last_evt > self.cfg.DOORBELL_EVENT_COOLDOWN:
                self._last_evt = time.time()
                path = save_snapshot(annotated, alerts)
                logger.info("DOORBELL EVENT (%.0f ms): %s -> %s", lat,
                            "; ".join(log_detection(a) for a in alerts), path)
                self.dashboard.broadcast(alerts)

            self.dashboard.update_frame(annotated)
            wait = delay - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
        self.cap.release()
        logger.info("Stopped.")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else Config.CAMERA_SOURCE
    DoorbellSystem(src).run()
