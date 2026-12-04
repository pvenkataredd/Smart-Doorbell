import cv2
import json
import time
import logging
import threading
from datetime import datetime
from flask import Flask, render_template, Response
from flask_socketio import SocketIO, emit
from config import Config

logger = logging.getLogger(__name__)


class DashboardServer:
    """
    Flask + Socket.IO server that streams:
      - MJPEG video to /video_feed
      - Real-time detection events via WebSocket
      - REST endpoint /api/detections for the log
    """

    def __init__(self):
        cfg = Config()
        self.app = Flask(
            __name__,
            template_folder=cfg.TEMPLATE_DIR,
            static_folder=cfg.STATIC_DIR,
        )
        self.app.config["SECRET_KEY"] = cfg.SECRET_KEY
        self.sio = SocketIO(self.app, cors_allowed_origins="*", async_mode="threading")
        self._frame = None
        self._frame_lock = threading.Lock()
        self._log = []
        self._max_log = 500
        self._host = cfg.FLASK_HOST
        self._port = cfg.FLASK_PORT
        self._register_routes()
        self._register_events()

    def _register_routes(self):
        @self.app.route("/")
        def index():
            return render_template("dashboard.html")

        @self.app.route("/video_feed")
        def video_feed():
            return Response(
                self._mjpeg_gen(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        @self.app.route("/api/detections")
        def api_detections():
            return (
                json.dumps(self._log[-100:]),
                200,
                {"Content-Type": "application/json"},
            )

        @self.app.route("/api/status")
        def api_status():
            return (
                json.dumps({
                    "status": "running",
                    "total_detections": len(self._log),
                    "timestamp": datetime.now().isoformat(),
                }),
                200,
                {"Content-Type": "application/json"},
            )

    def _register_events(self):
        @self.sio.on("connect")
        def on_connect():
            logger.info("Dashboard client connected.")
            emit("server_message", {"msg": "Connected to Obstacle Detection System"})

        @self.sio.on("disconnect")
        def on_disconnect():
            logger.info("Dashboard client disconnected.")

        @self.sio.on("request_log")
        def on_request_log():
            emit("detection_log", {"log": self._log[-100:]})

    def _mjpeg_gen(self):
        while True:
            with self._frame_lock:
                if self._frame is not None:
                    ok, buf = cv2.imencode(
                        ".jpg", self._frame, [cv2.IMWRITE_JPEG_QUALITY, 70]
                    )
                    if ok:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n"
                            + buf.tobytes()
                            + b"\r\n"
                        )
            time.sleep(0.04)

    def update_frame(self, frame):
        with self._frame_lock:
            self._frame = frame.copy() if frame is not None else None

    def broadcast(self, detections):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        events = []
        for det in detections:
            ev = {
                "timestamp": ts,
                "class_name": det.get("class_name", "unknown"),
                "confidence": det.get("confidence", 0),
                "distance": det.get("distance", "unknown"),
                "zone": det.get("zone", "unknown"),
                "urgency_score": det.get("urgency_score", 0),
            }
            events.append(ev)
            self._log.append(ev)

        if len(self._log) > self._max_log:
            self._log = self._log[-self._max_log:]

        if events:
            self.sio.emit("new_detections", {"detections": events})

    def run_background(self):
        t = threading.Thread(target=self._start, daemon=True, name="flask-srv")
        t.start()
        logger.info("Dashboard started on http://%s:%s", self._host, self._port)
        return t

    def _start(self):
        self.sio.run(
            self.app,
            host=self._host,
            port=self._port,
            debug=False,
            allow_unsafe_werkzeug=True,
        )