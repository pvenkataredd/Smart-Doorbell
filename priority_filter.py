import logging
from config import Config

logger = logging.getLogger(__name__)


class PriorityFilter:
    """
    Scores, ranks, and filters detections so only the most
    urgent obstacles trigger an audio alert.
        urgency = obstacle_priority x distance_weight
    """

    DIST_WEIGHT = {"close": 3.0, "medium": 2.0, "far": 1.0}

    def __init__(self):
        cfg = Config()
        self.pmap = cfg.OBSTACLE_PRIORITY
        self.default_p = cfg.DEFAULT_PRIORITY
        self.max_alerts = cfg.MAX_ALERTS_PER_CYCLE

    def _score(self, det):
        p = self.pmap.get(det.get("class_name", ""), self.default_p)
        w = self.DIST_WEIGHT.get(det.get("distance", "far"), 1.0)
        return p * w

    def filter_and_rank(self, detections):
        """
        1. Score every detection.
        2. Drop far + low-priority objects.
        3. Sort descending.
        4. Return top-N.
        """
        kept = []
        for det in detections:
            score = self._score(det)
            det["urgency_score"] = round(score, 2)
            cls = det.get("class_name", "")
            pri = self.pmap.get(cls, self.default_p)

            if det.get("distance") == "far" and pri < 6:
                logger.debug("Suppressed %s (far + low priority)", cls)
                continue

            kept.append(det)

        kept.sort(key=lambda d: d["urgency_score"], reverse=True)
        top = kept[: self.max_alerts]
        logger.debug("Priority filter: %d -> %d alerts", len(detections), len(top))
        return top