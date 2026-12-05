"""
Phone push notifications over the LAN via a self-hosted ntfy server running on the board.
No cloud: board -> ntfy (localhost) -> ntfy app on the phone (same WiFi).

Board:  ntfy serve --listen-http :2586 --attachment-cache-dir ~/ntfy-cache --base-url http://<board-ip>:2586
Phone:  ntfy app -> + -> topic "doorbell" -> "Use another server" -> http://<board-ip>:2586
"""
import os, queue, logging, threading, urllib.request
from config import Config

logger = logging.getLogger(__name__)


def _ascii(s):
    return str(s).encode("ascii", "ignore").decode() or "?"


class PhoneNotifier:
    def __init__(self):
        cfg = Config()
        self.cfg = cfg
        self.enabled = bool(cfg.NTFY_ENABLED and cfg.NTFY_URL)
        self._q = queue.Queue(maxsize=20)
        self._warned = False
        if self.enabled:
            threading.Thread(target=self._loop, daemon=True, name="ntfy").start()
            logger.info("Phone notifications -> %s", cfg.NTFY_URL)

    def send(self, ev):
        if not self.enabled:
            return
        try:
            self._q.put_nowait(ev)
        except queue.Full:
            pass

    def send_test(self):
        if not self.enabled:
            return False, "Phone notifications are disabled in config.py"
        ok, msg = self._post({"kind": "test"})
        return ok, msg

    def _loop(self):
        while True:
            self._post(self._q.get())

    def _post(self, ev):
        kind = ev.get("kind")
        delivery = ev.get("delivery")
        if kind == "known":
            title = f"{ev['identity']} is at the door"
            body = f"Recognized (match {float(ev.get('score', 0)):.2f}) in {ev.get('latency_ms', 0):.0f} ms on-device"
            prio, tags = "default", ["house", "white_check_mark"]
        elif kind == "unknown":
            title = "Unknown visitor at the door"
            body = "Not in the household. Open the dashboard to see who it is or save them."
            prio, tags = "urgent", ["rotating_light"]
        elif kind == "hidden":
            title = "Someone is at the door"
            body = "Face not visible."
            prio, tags = "high", ["bust_in_silhouette"]
        else:
            title, body, prio, tags = "Doorbell test", "Phone notifications are working.", "default", ["bell"]
        if delivery:
            title = "Possible delivery - " + title[0].lower() + title[1:]
            tags.append("package")

        headers = {"Title": _ascii(title), "Priority": prio, "Tags": ",".join(tags)}
        if self.cfg.DASHBOARD_URL:
            headers["Click"] = self.cfg.DASHBOARD_URL
        data = body.encode()
        snap = os.path.join(self.cfg.SNAPSHOT_DIR, ev.get("snapshot", "") or "")
        if self.cfg.NTFY_ATTACH_SNAPSHOT and ev.get("snapshot") and os.path.exists(snap):
            with open(snap, "rb") as f:
                data = f.read()
            headers["Filename"] = os.path.basename(snap)
            headers["Message"] = _ascii(body)
        try:
            req = urllib.request.Request(self.cfg.NTFY_URL, data=data, headers=headers, method="PUT")
            with urllib.request.urlopen(req, timeout=5) as r:
                r.read()
            self._warned = False
            return True, "Sent"
        except Exception as e:
            if not self._warned:
                logger.warning("Phone notification failed (%s). Is ntfy running on the board?", e)
                self._warned = True
            return False, f"Could not reach ntfy: {e}"
