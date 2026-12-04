import logging
from config import Config

logger = logging.getLogger(__name__)


class SpatialZoneClassifier:
    """
    Splits the frame into three vertical bands and classifies
    each detection's horizontal centre as left / center / right.
    """

    def __init__(self, frame_width=None):
        cfg = Config()
        self.frame_width = frame_width or cfg.FRAME_WIDTH
        self.left_bound = cfg.ZONE_LEFT_BOUNDARY
        self.right_bound = cfg.ZONE_RIGHT_BOUNDARY

    def classify(self, bbox_center_x):
        if self.frame_width <= 0:
            return "center"
        norm = bbox_center_x / self.frame_width
        if norm < self.left_bound:
            return "left"
        if norm > self.right_bound:
            return "right"
        return "center"

    def enrich(self, detections):
        """Add a 'zone' key to every detection dict in-place."""
        for det in detections:
            cx = det.get("bbox_center", (self.frame_width / 2, 0))[0]
            det["zone"] = self.classify(cx)
        return detections