#!/usr/bin/env python3
"""
Enroll household members into the local face DB.

From photos (folder per person):
    known_faces/Anish/*.jpg
    known_faces/Pranav/*.jpg
    python3 enroll.py --from-folders known_faces

From the board camera (look at it, move your head a bit):
    python3 enroll.py --name Anish --camera /dev/video0 --shots 15

List / remove:
    python3 enroll.py --list
    python3 enroll.py --remove Anish
"""
import os, sys, glob, time, argparse
import cv2, numpy as np
from config import Config
from face_recognizer import FaceRecognizer

IMG_EXT = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG")


def load_db():
    p = Config.FACE_DB_PATH
    if os.path.exists(p):
        d = np.load(p)
        return list(d["names"]), list(d["embs"])
    return [], []


def save_db(names, embs):
    os.makedirs(os.path.dirname(Config.FACE_DB_PATH), exist_ok=True)
    np.savez(Config.FACE_DB_PATH, names=np.array(names),
             embs=np.array(embs, np.float32).reshape(-1, 128))
    print(f"Saved {len(names)} embeddings for {len(set(names))} people -> {Config.FACE_DB_PATH}")


def embed_image(fr, img):
    faces = fr.detect_faces(img)
    if len(faces) == 0:
        return None
    f = faces[faces[:, -1].argmax()]
    return fr.embed(img, f)


def from_folders(fr, root, names, embs):
    for person in sorted(os.listdir(root)):
        pdir = os.path.join(root, person)
        if not os.path.isdir(pdir):
            continue
        files = [f for e in IMG_EXT for f in glob.glob(os.path.join(pdir, e))]
        ok = 0
        for f in files:
            img = cv2.imread(f)
            if img is None:
                continue
            if max(img.shape[:2]) > 1280:               # keep detector fast
                s = 1280 / max(img.shape[:2])
                img = cv2.resize(img, None, fx=s, fy=s)
            e = embed_image(fr, img)
            if e is None:
                print(f"  no face: {f}")
                continue
            names.append(person); embs.append(e); ok += 1
        print(f"{person}: {ok}/{len(files)} images enrolled")


def from_camera(fr, name, src, shots, names, embs):
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src, cv2.CAP_V4L2)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {src}")
    got, tries = 0, 0
    print(f"Enrolling {name}: look at the camera, turn your head slightly between shots")
    while got < shots and tries < shots * 20:
        ok, frame = cap.read(); tries += 1
        if not ok:
            time.sleep(0.05); continue
        e = embed_image(fr, frame)
        if e is None:
            continue
        names.append(name); embs.append(e); got += 1
        os.makedirs(os.path.join(Config.KNOWN_FACES_DIR, name), exist_ok=True)
        cv2.imwrite(os.path.join(Config.KNOWN_FACES_DIR, name, f"cam_{int(time.time()*1000)}.jpg"), frame)
        print(f"  shot {got}/{shots}")
        time.sleep(0.4)
    cap.release()
    if got == 0:
        sys.exit("No face captured, check lighting / distance.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-folders")
    ap.add_argument("--name")
    ap.add_argument("--camera", default="/dev/video0")
    ap.add_argument("--shots", type=int, default=15)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--remove")
    a = ap.parse_args()

    names, embs = load_db()
    if a.list:
        for n in sorted(set(names)):
            print(f"{n}: {names.count(n)} embeddings")
        sys.exit()
    if a.remove:
        keep = [i for i, n in enumerate(names) if n != a.remove]
        save_db([names[i] for i in keep], [embs[i] for i in keep]); sys.exit()

    fr = FaceRecognizer()
    if a.from_folders:
        from_folders(fr, a.from_folders, names, embs)
    elif a.name:
        from_camera(fr, a.name, a.camera, a.shots, names, embs)
    else:
        ap.print_help(); sys.exit(1)
    save_db(names, embs)
