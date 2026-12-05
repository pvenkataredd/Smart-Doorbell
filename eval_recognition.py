#!/usr/bin/env python3
"""
Numbers for the report: known/unknown accuracy + latency on the board.

Layout:
    test_faces/Anish/*.jpg      (people who ARE enrolled, different photos than enrollment)
    test_faces/unknown/*.jpg    (people who are NOT enrolled)

    python3 eval_recognition.py test_faces
Also sweeps the cosine threshold so you can justify the one in config.py.
"""
import os, sys, glob, time
import cv2, numpy as np
from face_recognizer import FaceRecognizer

root = sys.argv[1] if len(sys.argv) > 1 else "test_faces"
fr = FaceRecognizer()
rows, lat_det, lat_emb = [], [], []

for person in sorted(os.listdir(root)):
    for f in sorted(glob.glob(os.path.join(root, person, "*"))):
        img = cv2.imread(f)
        if img is None:
            continue
        t0 = time.time(); faces = fr.detect_faces(img); t1 = time.time()
        if len(faces) == 0:
            rows.append((person, None, 0.0)); continue
        e = fr.embed(img, faces[faces[:, -1].argmax()]); t2 = time.time()
        lat_det.append((t1 - t0) * 1000); lat_emb.append((t2 - t1) * 1000)
        best = "unknown", -1.0
        if len(fr.embs):
            s = fr.embs @ e; i = int(s.argmax()); best = fr.names[i], float(s[i])
        rows.append((person, best[0], best[1]))

print(f"images={len(rows)}  no-face={sum(r[1] is None for r in rows)}")
if lat_det:
    print(f"latency: detect {np.mean(lat_det):.0f} ms, embed {np.mean(lat_emb):.0f} ms (mean)")

print("\nthresh  acc    known->correct  unknown->rejected  known->unknown(FN)  unknown->accepted(FP)")
for th in np.arange(0.25, 0.56, 0.025):
    tp = fn = tn = fp = wrong = 0
    for truth, name, s in rows:
        pred = name if (name is not None and s >= th) else "unknown"
        if truth == "unknown":
            tn += pred == "unknown"; fp += pred != "unknown"
        else:
            tp += pred == truth; fn += pred == "unknown"; wrong += pred not in (truth, "unknown")
    tot = tp + fn + tn + fp + wrong
    print(f"{th:5.3f}  {(tp+tn)/max(tot,1):.3f}  {tp:14d}  {tn:17d}  {fn:18d}  {fp:21d}")
