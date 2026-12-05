import time
import logging
from detector import ObstacleDetector
from distance_Estimator import DistanceEstimator
from utils import compute_iou
from config import Config

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    One frame in, enriched detections out:
        YOLOv8n detect -> distance -> face ID (known/unknown) -> delivery flag
    Drawing is done separately (utils.draw_overlay) so the video stream stays fast.
    """

    def __init__(self):
        cfg = Config()
        self.cfg = cfg
        self.detector = ObstacleDetector()
        self.distance = DistanceEstimator()
        self.faces = None
        if cfg.ENABLE_FACE_RECOGNITION:
            try:
                from face_recognizer import FaceRecognizer
                self.faces = FaceRecognizer()
            except Exception as e:
                logger.error("Face recognition disabled: %s", e)
        self._last_ids = []   # (bbox, identity info) from the last recognition run
        self._last_face_t = 0.0
        self.t_det = self.t_face = 0.0   # ms, last frame
        logger.info("InferencePipeline ready.")

    def reset_tracking(self):
        """Force a fresh recognition on the next frame (e.g. after enrolling someone)."""
        self._last_ids = []
        self._last_face_t = 0.0

    def process(self, frame):
        t = time.time()
        dets = self.detector.detect(frame)
        self.t_det = (time.time() - t) * 1000

        self.distance.enrich(dets)

        t = time.time()
        self._recognize(frame, dets)
        self.t_face = (time.time() - t) * 1000

        self._flag_delivery(dets)
        return dets

    # ------------------------------------------------------------------
    def _recognize(self, frame, dets):
        people = [d for d in dets if d["class_name"] == "person"]
        if not people:
            self._last_ids = []
            return
        if self.faces is None:
            for d in people:
                d["identity"] = "unknown"; d["match_score"] = 0.0
            return

        # match each person to a previous box so identity carries across frames
        carried = []
        for d in people:
            best = max(self._last_ids, key=lambda t: compute_iou(t[0], d["bbox"]), default=None)
            carried.append(best[1] if best and compute_iou(best[0], d["bbox"]) > 0.3 else None)

        need_fast = any(c is None or c.get("identity") == "no-face" for c in carried)
        interval = self.cfg.FACE_RETRY_SEC if need_fast else self.cfg.FACE_RECHECK_SEC
        now = time.time()
        if now - self._last_face_t >= interval:
            self._last_face_t = now
            for d in people:
                r = self.faces.identify_person(frame, d["bbox"])
                if r:
                    d.update(r)
                    d["fresh"] = True            # recognition actually ran on this frame
                else:
                    d["identity"] = "no-face"; d["match_score"] = 0.0
        else:
            for d, c in zip(people, carried):
                if c:
                    d.update(c)
                else:
                    d["identity"] = "no-face"; d["match_score"] = 0.0
        self._last_ids = [(d["bbox"], {"identity": d["identity"], "match_score": d["match_score"]})
                          for d in people]

    def _flag_delivery(self, dets):
        items = [d for d in dets if d["class_name"] in self.cfg.DELIVERY_ITEMS]
        for d in dets:
            if d["class_name"] != "person":
                continue
            x1, y1, x2, y2 = d["bbox"]
            for it in items:
                cx, cy = it["bbox_center"]
                if x1 - 20 <= cx <= x2 + 20 and y1 <= cy <= y2 + 20:
                    d["delivery"] = True
                    break
