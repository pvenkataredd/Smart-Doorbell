import cv2, numpy as np, logging
from config import Config
logger = logging.getLogger(__name__)


class ObstacleDetector:
    """YOLOv8n via OpenCV DNN (ONNX, CPU). Same interface as the ECE629 detector."""

    def __init__(self, use_tensorrt=None):
        self.cfg = Config()
        self.size = self.cfg.MODEL_INPUT_SIZE
        self.class_names = self.cfg.COCO_CLASSES
        self.net = cv2.dnn.readNetFromONNX(self.cfg.ONNX_PATH)
        logger.info("Loaded ONNX model %s", self.cfg.ONNX_PATH)

    def detect(self, frame):
        if frame is None or frame.size == 0:
            return []
        H, W = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (self.size, self.size), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0].T            # (N, 84)
        scores = out[:, 4:]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = conf >= self.cfg.CONFIDENCE_THRESHOLD
        out, cls, conf = out[keep], cls[keep], conf[keep]
        if len(out) == 0:
            return []
        sx, sy = W / self.size, H / self.size
        boxes = [[int((x - w / 2) * sx), int((y - h / 2) * sy), int(w * sx), int(h * sy)]
                 for x, y, w, h in out[:, :4]]
        idx = cv2.dnn.NMSBoxes(boxes, conf.tolist(),
                               self.cfg.CONFIDENCE_THRESHOLD, self.cfg.IOU_THRESHOLD)
        dets = []
        for i in np.array(idx).flatten():
            name = self.class_names[int(cls[i])]
            if name not in self.cfg.RELEVANT_CLASSES:
                continue
            x, y, w, h = boxes[i]
            x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
            dets.append({
                "class_name": name, "class_id": int(cls[i]),
                "confidence": round(float(conf[i]), 3),
                "bbox": (x1, y1, x2, y2),
                "bbox_center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                "bbox_area_ratio": round(max(x2 - x1, 1) * max(y2 - y1, 1) / float(H * W), 5),
            })
        return dets

    def detect_and_annotate(self, frame):
        dets = self.detect(frame)
        out = frame.copy()
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, f"{d['class_name']} {d['confidence']:.2f}",
                        (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)
        return out, dets
