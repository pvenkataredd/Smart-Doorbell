import os


class Config:
    """Central configuration for the entire Obstacle Detection System."""

    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "models")
    ONNX_PATH = os.path.join(MODEL_DIR, "yolov8n.onnx")
    TENSORRT_ENGINE_PATH = os.path.join(MODEL_DIR, "best.engine")
    LOG_DIR = os.path.join(BASE_DIR, "logs")
    LOG_FILE = os.path.join(LOG_DIR, "detections.log")
    SNAPSHOT_DIR = os.path.join(LOG_DIR, "snapshots")
    DATA_DIR = os.path.join(BASE_DIR, "data", "indoor_obstacles")
    TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
    STATIC_DIR = os.path.join(BASE_DIR, "static")

    # Camera
    CAMERA_SOURCE = "photo.jpg"  # image/video path, or "/dev/videoN" for the webcam
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS_TARGET = 15          # dashboard stream fps (inference runs async in its own thread)

    # YOLOv8
    CONFIDENCE_THRESHOLD = 0.45
    IOU_THRESHOLD = 0.50
    MODEL_INPUT_SIZE = 320
    USE_TENSORRT = False  # Set True after running export_tensorrt.py

    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus",
        "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    # Priority (higher = more dangerous)
    OBSTACLE_PRIORITY = {
        "person": 10, "dog": 8, "cat": 6,
        "car": 7, "truck": 7, "bus": 7, "bicycle": 7, "motorcycle": 7,
        "backpack": 8, "suitcase": 8, "handbag": 8,
    }
    RELEVANT_CLASSES = set(OBSTACLE_PRIORITY)  # only these are reported
    DOORBELL_EVENT_COOLDOWN = 5.0  # seconds between saved snapshots
    DEFAULT_PRIORITY = 5

    # Face recognition (known / unknown visitor)
    YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
    SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")
    KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
    FACE_DB_PATH = os.path.join(KNOWN_FACES_DIR, "embeddings.npz")
    FACE_DET_THRESHOLD = 0.7      # YuNet face confidence
    FACE_MATCH_THRESHOLD = 0.363  # SFace cosine; OpenCV's recommended value, tune with eval_recognition.py
    FACE_MIN_SIZE = 40            # px; smaller faces are skipped (too far to trust)
    FACE_RECHECK_SEC = 2.0        # re-run recognition on an already-identified person this often
    FACE_RETRY_SEC = 0.5          # retry sooner when last result was no-face / a new person appeared
    FACE_DET_MAX_SIDE = 320       # downscale the head crop before YuNet (faster, same accuracy)
    ENABLE_FACE_RECOGNITION = True
    EVENT_CSV = os.path.join(LOG_DIR, "visits.csv")
    # Phone notifications (self-hosted ntfy on the board, LAN only). See notifier.py
    NTFY_ENABLED = True
    NTFY_URL = "http://127.0.0.1:2586/doorbell"
    NTFY_ATTACH_SNAPSHOT = True
    DASHBOARD_URL = ""            # e.g. "http://10.82.218.50:5000" -> tapping the notification opens the dashboard

    # Doorbell visit logic
    VISIT_GAP_SEC = 4.0           # nobody near the door this long -> visit over
    KNOWN_COOLDOWN_SEC = 60.0     # don't re-announce the same known person within this
    UNKNOWN_COOLDOWN_SEC = 20.0
    HIDDEN_FACE_ANNOUNCE_SEC = 3.0  # person at the door but no face for this long -> announce anyway
    ANNOUNCE_DISTANCES = {"close", "medium"}
    DELIVERY_ITEMS = {"backpack", "handbag", "suitcase"}  # stretch: person + parcel-like object

    # Distance estimation thresholds (bbox area / frame area)
    DISTANCE_CLOSE_THRESHOLD = 0.15
    DISTANCE_MEDIUM_THRESHOLD = 0.05

    # Spatial zones
    ZONE_LEFT_BOUNDARY = 0.33
    ZONE_RIGHT_BOUNDARY = 0.66

    # Audio
    TTS_RATE = 170
    TTS_VOLUME = 1.0
    AUDIO_COOLDOWN = 2.5
    MAX_ALERTS_PER_CYCLE = 3

    # Flask
    FLASK_HOST = "0.0.0.0"
    FLASK_PORT = 5000
    SECRET_KEY = "offline_doorbell_2026"

    # Fine-Tuning
    FINETUNE_EPOCHS = 50
    FINETUNE_BATCH = 16
    FINETUNE_IMGSZ = 640
    FINETUNE_LR = 0.01
    FINETUNE_DATA_YAML = os.path.join(DATA_DIR, "data.yaml")

    @staticmethod
    def ensure_dirs():
        """Create every required directory if missing."""
        for d in [
            Config.MODEL_DIR, Config.LOG_DIR, Config.SNAPSHOT_DIR,
            Config.DATA_DIR, Config.TEMPLATE_DIR, Config.STATIC_DIR, Config.KNOWN_FACES_DIR,
        ]:
            os.makedirs(d, exist_ok=True)