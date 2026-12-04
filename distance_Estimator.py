import logging
from config import Config

logger = logging.getLogger(__name__)


class DistanceEstimator:
    """
    Maps bounding-box-area / frame-area ratio to a distance category.
        ratio >= 0.15  ->  close
        ratio >= 0.05  ->  medium
        ratio <  0.05  ->  far
    """

    def __init__(self):
        cfg = Config()
        self.close_thresh = cfg.DISTANCE_CLOSE_THRESHOLD
        self.medium_thresh = cfg.DISTANCE_MEDIUM_THRESHOLD

    def estimate(self, bbox_area_ratio):
        if bbox_area_ratio >= self.close_thresh:
            return "close"
        if bbox_area_ratio >= self.medium_thresh:
            return "medium"
        return "far"

    def enrich(self, detections):
        """Add a 'distance' key to every detection dict in-place."""
        for det in detections:
            det["distance"] = self.estimate(det.get("bbox_area_ratio", 0))
        return detections