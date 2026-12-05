"""
Known / unknown visitor recognition, fully offline.

Detector  : YuNet   (cv2.FaceDetectorYN)   ~230 KB ONNX
Embedding : SFace   (cv2.FaceRecognizerSF) ~37 MB ONNX, 128-d MobileFaceNet-style
Matching  : cosine similarity vs. a local .npz database of enrolled people
"""
import os, logging, threading
from collections import Counter
import cv2, numpy as np
from config import Config

logger = logging.getLogger(__name__)


class FaceRecognizer:
    def __init__(self):
        cfg = Config()
        self.cfg = cfg
        if not (os.path.exists(cfg.YUNET_PATH) and os.path.exists(cfg.SFACE_PATH)):
            raise FileNotFoundError(
                f"Face models missing. Put {os.path.basename(cfg.YUNET_PATH)} and "
                f"{os.path.basename(cfg.SFACE_PATH)} in {cfg.MODEL_DIR}")
        self.det = cv2.FaceDetectorYN.create(
            cfg.YUNET_PATH, "", (320, 320), cfg.FACE_DET_THRESHOLD, 0.3, 50)
        self.rec = cv2.FaceRecognizerSF.create(cfg.SFACE_PATH, "")
        self._write_lock = threading.Lock()
        self._db = self._load_db()          # (names list, embs array) swapped atomically
        logger.info("FaceRecognizer ready, known people: %s", dict(self.people()))

    # ---------- database ----------
    @property
    def names(self):
        return self._db[0]

    @property
    def embs(self):
        return self._db[1]

    def _load_db(self):
        p = self.cfg.FACE_DB_PATH
        if not os.path.exists(p):
            logger.warning("No face DB at %s, everyone will be 'unknown'. Run enroll.py", p)
            return [], np.zeros((0, 128), np.float32)
        d = np.load(p, allow_pickle=False)
        return [str(n) for n in d["names"]], d["embs"].astype(np.float32).reshape(-1, 128)

    def reload(self):
        self._db = self._load_db()

    def people(self):
        return sorted(Counter(self._db[0]).items())

    def _save(self, names, embs):
        os.makedirs(os.path.dirname(self.cfg.FACE_DB_PATH), exist_ok=True)
        tmp = self.cfg.FACE_DB_PATH + ".tmp.npz"
        np.savez(tmp, names=np.array(names, dtype=str), embs=np.asarray(embs, np.float32).reshape(-1, 128))
        os.replace(tmp, self.cfg.FACE_DB_PATH)
        self._db = (list(names), np.asarray(embs, np.float32).reshape(-1, 128))

    def add_embeddings(self, name, embs):
        """Append embeddings for `name`, persist to disk, take effect immediately."""
        embs = np.asarray(embs, np.float32).reshape(-1, 128)
        with self._write_lock:
            names, cur = self._db
            self._save(names + [name] * len(embs), np.vstack([cur, embs]) if len(cur) else embs)
        logger.info("Enrolled %s (+%d embeddings)", name, len(embs))

    def remove_person(self, name):
        """Delete every embedding for `name`. Returns how many were removed."""
        with self._write_lock:
            names, embs = self._db
            keep = [i for i, n in enumerate(names) if n != name]
            removed = len(names) - len(keep)
            if removed:
                self._save([names[i] for i in keep], embs[keep] if keep else np.zeros((0, 128), np.float32))
        logger.info("Removed %s (%d embeddings)", name, removed)
        return removed

    # ---------- core ----------
    def detect_faces(self, img):
        """Returns array of YuNet rows (x, y, w, h, 10 landmarks, score) or empty."""
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return np.zeros((0, 15), np.float32)
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        return faces if faces is not None else np.zeros((0, 15), np.float32)

    def embed(self, img, face_row):
        aligned = self.rec.alignCrop(img, face_row)   # 112x112 aligned using landmarks
        f = self.rec.feature(aligned).flatten().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)

    def match(self, emb):
        """Returns (name, cosine score). name='unknown' if below threshold."""
        names, embs = self._db
        if len(embs) == 0:
            return "unknown", 0.0
        sims = embs @ emb                                # embs are L2-normalised
        i = int(sims.argmax())
        s = float(sims[i])
        return (names[i] if s >= self.cfg.FACE_MATCH_THRESHOLD else "unknown"), s

    def identify_person(self, frame, bbox):
        """
        Look for a face inside a person box (top 60% of it, where the head is).
        Returns dict(identity, match_score, face_bbox, embedding) or None if no face visible.
        """
        x1, y1, x2, y2 = bbox
        H, W = frame.shape[:2]
        pad = int(0.1 * (x2 - x1))
        cx1, cx2 = max(0, x1 - pad), min(W, x2 + pad)
        cy1, cy2 = max(0, y1 - pad), min(H, y1 + int(0.6 * (y2 - y1)))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        s = min(1.0, self.cfg.FACE_DET_MAX_SIDE / max(crop.shape[:2]))
        small = cv2.resize(crop, None, fx=s, fy=s) if s < 1.0 else crop
        faces = self.detect_faces(small)
        if len(faces) == 0:
            return None
        f = faces[faces[:, -1].argmax()].copy()          # most confident face
        f[:14] /= s                                      # back to full-res crop coords
        if f[2] < self.cfg.FACE_MIN_SIZE or f[3] < self.cfg.FACE_MIN_SIZE:
            return None                                  # too small to trust
        emb = self.embed(crop, f)
        name, score = self.match(emb)
        fx, fy, fw, fh = f[:4].astype(int)
        return {"identity": name, "match_score": round(score, 3),
                "face_bbox": (cx1 + fx, cy1 + fy, cx1 + fx + fw, cy1 + fy + fh),
                "embedding": emb}
