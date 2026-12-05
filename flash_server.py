import re
import cv2
import time
import logging
import threading
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request, send_from_directory, abort
from flask_socketio import SocketIO, emit
from config import Config
from utils import load_visit_history

logger = logging.getLogger(__name__)
NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 _-]{0,29}$")


class DashboardServer:
    """
    Flask + Socket.IO, LAN only, no internet:
      /                 dashboard
      /video_feed       MJPEG live stream (JPEG encoded once per frame, shared by all clients)
      /snapshots/<f>    saved visit images
      /api/events       visit history
      /api/people       enrolled people
      /api/enroll       POST {event_id, name}: turn an unknown visitor into a known one
    Socket events out: visitor, event_update, metrics, people
    """

    def __init__(self):
        cfg = Config()
        self.cfg = cfg
        self.app = Flask(__name__, template_folder=cfg.TEMPLATE_DIR, static_folder=cfg.STATIC_DIR)
        self.app.config["SECRET_KEY"] = cfg.SECRET_KEY
        self.sio = SocketIO(self.app, cors_allowed_origins="*", async_mode="threading")
        self._jpeg = None
        self._ver = 0
        self._cv = threading.Condition()
        self.events = load_visit_history(200)
        self._host, self._port = cfg.FLASK_HOST, cfg.FLASK_PORT
        # set by main.py
        self.on_enroll = None     # fn(event_id, name) -> (ok, msg)
        self.get_people = lambda: []
        self.on_test_notify = None   # fn() -> (ok, msg)
        self.on_remove = None        # fn(name) -> (ok, msg)
        self._register_routes()
        self._register_events()

    # ---------------- routes ----------------
    def _register_routes(self):
        app = self.app

        @app.route("/")
        def index():
            return render_template("dashboard.html")

        @app.route("/video_feed")
        def video_feed():
            return Response(self._mjpeg_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

        @app.route("/snapshots/<path:fn>")
        def snapshots(fn):
            if "/" in fn or ".." in fn:
                abort(404)
            return send_from_directory(self.cfg.SNAPSHOT_DIR, fn, max_age=3600)

        @app.route("/api/events")
        def api_events():
            return jsonify(self.events[-200:])

        @app.route("/api/people")
        def api_people():
            return jsonify([{"name": n, "count": c} for n, c in self.get_people()])

        @app.route("/api/enroll", methods=["POST"])
        def api_enroll():
            body = request.get_json(silent=True) or {}
            name = str(body.get("name", "")).strip()
            eid = str(body.get("event_id", ""))
            if not NAME_RE.match(name):
                return jsonify(ok=False, msg="Use letters/numbers, up to 30 chars"), 400
            if not self.on_enroll:
                return jsonify(ok=False, msg="Enrollment unavailable"), 503
            ok, msg = self.on_enroll(eid, name)
            return jsonify(ok=ok, msg=msg), (200 if ok else 400)

        @app.route("/api/people/<name>", methods=["DELETE"])
        def api_remove(name):
            if not self.on_remove:
                return jsonify(ok=False, msg="Unavailable"), 503
            ok, msg = self.on_remove(name)
            return jsonify(ok=ok, msg=msg), (200 if ok else 404)

        @app.route("/api/test_notify", methods=["POST"])
        def api_test_notify():
            if not self.on_test_notify:
                return jsonify(ok=False, msg="Unavailable"), 503
            ok, msg = self.on_test_notify()
            return jsonify(ok=ok, msg=msg), (200 if ok else 502)

        @app.route("/api/status")
        def api_status():
            return jsonify(status="running", visits=len(self.events),
                           timestamp=datetime.now().isoformat())

    def _register_events(self):
        @self.sio.on("connect")
        def on_connect():
            logger.info("Dashboard client connected.")

        @self.sio.on("disconnect")
        def on_disconnect():
            logger.info("Dashboard client disconnected.")

    # ---------------- video ----------------
    def update_frame(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        with self._cv:
            self._jpeg = buf.tobytes()
            self._ver += 1
            self._cv.notify_all()

    def _mjpeg_gen(self):
        last = -1
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._ver != last, timeout=2.0)
                if self._jpeg is None or self._ver == last:
                    continue
                last, jpg = self._ver, self._jpeg
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"

    # ---------------- pushes ----------------
    def push_event(self, ev):
        self.events.append(ev)
        self.events = self.events[-500:]
        self.sio.emit("visitor", ev)

    def update_event(self, event_id, **changes):
        for ev in self.events:
            if ev["id"] == event_id:
                ev.update(changes)
                self.sio.emit("event_update", ev)
                break

    def push_metrics(self, m):
        self.sio.emit("metrics", m)

    def push_people(self):
        self.sio.emit("people", [{"name": n, "count": c} for n, c in self.get_people()])

    # ---------------- run ----------------
    def run_background(self):
        t = threading.Thread(target=self._start, daemon=True, name="flask-srv")
        t.start()
        logger.info("Dashboard started on http://%s:%s", self._host, self._port)
        return t

    def _start(self):
        self.sio.run(self.app, host=self._host, port=self._port, debug=False,
                     allow_unsafe_werkzeug=True, log_output=False)
