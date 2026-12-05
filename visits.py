"""
Doorbell visit logic: turns a stream of per-frame detections into a few meaningful events.

- A visit starts when a person is at the door (close/medium distance) and ends after
  VISIT_GAP_SEC with nobody there.
- Each identity is announced once per cooldown (known 60 s, unknown 20 s by default),
  as soon as a fresh face match is available.
- If someone stands at the door but their face is never visible, announce
  "face not visible" after HIDDEN_FACE_ANNOUNCE_SEC.
"""
from config import Config


class VisitManager:
    def __init__(self):
        self.cfg = Config()
        self.visit_id = 0
        self.active = False
        self._since = 0.0
        self._last_person = 0.0
        self._hidden_done = False
        self._announced_this_visit = False
        self._last_announce = {}            # identity -> time

    def update(self, dets, now):
        """Returns a list of (det, kind) to announce. kind in known|unknown|hidden."""
        people = [d for d in dets if d["class_name"] == "person"
                  and d.get("distance") in self.cfg.ANNOUNCE_DISTANCES]
        if not people:
            if self.active and now - self._last_person > self.cfg.VISIT_GAP_SEC:
                self.active = False
            return []

        self._last_person = now
        if not self.active:
            self.active = True
            self.visit_id += 1
            self._since = now
            self._hidden_done = False
            self._announced_this_visit = False

        out = []
        for d in people:
            ident = d.get("identity")
            if not d.get("fresh") or ident in (None, "no-face"):
                continue
            kind = "unknown" if ident == "unknown" else "known"
            cool = self.cfg.UNKNOWN_COOLDOWN_SEC if kind == "unknown" else self.cfg.KNOWN_COOLDOWN_SEC
            if now - self._last_announce.get(ident, -1e9) >= cool:
                self._last_announce[ident] = now
                out.append((d, kind))

        if out:
            self._announced_this_visit = True
        elif (not self._announced_this_visit and not self._hidden_done
              and now - self._since >= self.cfg.HIDDEN_FACE_ANNOUNCE_SEC
              and all(d.get("identity") == "no-face" for d in people)):
            self._hidden_done = True
            self._announced_this_visit = True
            out.append((max(people, key=lambda d: d["bbox_area_ratio"]), "hidden"))
        return out
