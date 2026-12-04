import cv2
import time
import logging
from detector import ObstacleDetector
from distance_Estimator import DistanceEstimator
from spatial_Zone import SpatialZoneClassifier
from priority_filter import PriorityFilter
from config import Config

logger = logging.getLogger(__name__)

DIST_COLOR = {
    "close":  (0, 0, 255),
    "medium": (0, 200, 255),
    "far":    (0, 255, 0),
}


class InferencePipeline:
    """
    Chains the four processing stages on a single frame:
        detect -> distance -> zone -> priority
    Returns an annotated frame plus the filtered alert list.
    """

    def __init__(self, use_tensorrt=None):
        cfg = Config()
        self.detector = ObstacleDetector(use_tensorrt=use_tensorrt)
        self.distance = DistanceEstimator()
        self.zone = SpatialZoneClassifier(frame_width=cfg.FRAME_WIDTH)
        self.priority = PriorityFilter()
        self._fc = 0
        self._ft = time.time()
        self.fps = 0.0
        logger.info("InferencePipeline ready.")

    def _update_fps(self):
        self._fc += 1
        elapsed = time.time() - self._ft
        if elapsed >= 1.0:
            self.fps = self._fc / elapsed
            self._fc = 0
            self._ft = time.time()

    def process(self, frame):
        """
        Parameters
        ----------
        frame : numpy.ndarray  BGR image from the webcam.

        Returns
        -------
        annotated    : numpy.ndarray
        prioritized  : list[dict]   top-urgency detections for audio
        all_dets     : list[dict]   every enriched detection
        fps          : float
        """
        # 1) detect + draw boxes
        annotated, raw = self.detector.detect_and_annotate(frame)

        # 2) enrich
        enriched = self.distance.enrich(raw)
        enriched = self.zone.enrich(enriched)

        # 3) rank and filter
        prioritized = self.priority.filter_and_rank(enriched)

        # fps overlay
        self._update_fps()
        cv2.putText(
            annotated,
            f"FPS: {self.fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # distance / zone overlay per detection
        for det in enriched:
            x1, _, _, y2 = det["bbox"]
            info = f"{det['distance']} | {det['zone']}"
            color = DIST_COLOR.get(det["distance"], (255, 255, 255))
            cv2.putText(
                annotated, info, (x1, y2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )

        return annotated, prioritized, enriched, self.fps
