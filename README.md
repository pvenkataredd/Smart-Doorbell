# Offline Smart Doorbell (ECE 535/635)

Team: Parinitha, Pranav, Anish

A doorbell that recognizes who is at the door (household member vs. unknown visitor) entirely
on the edge device, an **Arduino UNO Q** (Qualcomm QRB2210, CPU only). No cloud, no subscription:
video and faces never leave the local network.

## Pipeline
```
USB camera (640x480 MJPG)
  -> YOLOv8n (ONNX, OpenCV DNN)        person + object detection
  -> distance gate (bbox area)         only people actually at the door
  -> YuNet face detector               inside the head region of each person
  -> SFace 128-d embedding             aligned 112x112 face
  -> cosine match vs local DB          known (name) / unknown / face not visible
  -> visit logic                       one alert per visit, per-person cooldowns
  -> snapshot + face crop + logs/visits.csv
  -> live dashboard + phone notification (ntfy, LAN)
```
Video streaming and inference run in separate threads, so the dashboard video stays at ~15 fps
while detection runs at ~3.5 fps (~280 ms per frame, YOLO is ~95% of that).

## Features
- Known / unknown visitor recognition, enrollment from the camera, photos, or the dashboard
- Visit-based alerts: "Anish is at the door", "Unknown visitor", "Someone's here (face not visible)"
- Delivery heuristic (stretch goal): person overlapping a backpack/handbag/suitcase
- Dashboard (`http://<board-ip>:5000`): live video, "at the door" card, visitor timeline with
  snapshots, today's counts, edge metrics (fps, YOLO/face ms, CPU temp/load, memory)
- Save an unknown visitor as a household member from their timeline card; remove people with the × button
- Alerts on any device on the LAN: banner, chime, spoken name, vibration
- Phone push notifications with the snapshot via a self-hosted ntfy server on the board

## Files
| File | What it does |
|---|---|
| `main.py` | Entry point: camera loop, inference worker, visit events |
| `inference_pipeline.py` | YOLO -> distance -> face ID -> delivery flag |
| `detector.py` | YOLOv8n via OpenCV DNN |
| `face_recognizer.py` | YuNet + SFace, face DB (add/remove) |
| `visits.py` | Turns per-frame detections into doorbell events |
| `flash_server.py` | Flask + Socket.IO dashboard server and API |
| `notifier.py` | Phone notifications via ntfy |
| `enroll.py` | Enroll / list / remove people from the command line |
| `eval_recognition.py` | Accuracy + latency evaluation across thresholds |
| `config.py` | All settings |
| `templates/`, `static/` | Dashboard (no external resources) |

## Setup on the UNO Q
```bash
pip3 install opencv-python-headless flask flask-socketio numpy   # OpenCV >= 4.5.4
./get_face_models.sh          # YuNet (~230 KB) + SFace (~37 MB) into models/
```
`models/yolov8n.onnx` is not in the repo. Export it with
`yolo export model=yolov8n.pt format=onnx imgsz=320` (ultralytics) and copy it to `models/`.

## Enroll people
```bash
python3 enroll.py --name Anish --camera /dev/video0 --shots 15
python3 enroll.py --from-folders known_faces     # or known_faces/<Name>/*.jpg
python3 enroll.py --list
python3 enroll.py --remove Anish
```
Unknown visitors can also be saved from the dashboard.

## Run
```bash
python3 main.py /dev/video0
```
Open `http://<board-ip>:5000` and tap anywhere to enable sound.

## Phone notifications (optional)
On the board:
```bash
ntfy serve --listen-http :2586 --cache-file ~/ntfy-cache/cache.db \
  --attachment-cache-dir ~/ntfy-cache/att --base-url http://<board-ip>:2586
```
On the phone: ntfy app -> + -> topic `doorbell` -> use another server `http://<board-ip>:2586`
(Android: enable instant delivery). Test with the "Test phone" button on the dashboard.

## Evaluate
```bash
# test_faces/<EnrolledName>/*.jpg (not used for enrollment), test_faces/unknown/*.jpg
python3 eval_recognition.py test_faces
```

## Tuning (config.py)
- `FACE_MATCH_THRESHOLD` (0.363): higher = fewer strangers accepted, more family rejected
- `FACE_DET_THRESHOLD` (0.7), `FACE_MIN_SIZE` (40 px)
- `FACE_RECHECK_SEC` / `FACE_RETRY_SEC`: how often recognition re-runs
- `KNOWN_COOLDOWN_SEC`, `UNKNOWN_COOLDOWN_SEC`, `VISIT_GAP_SEC`: alert behavior
- `NTFY_URL`, `DASHBOARD_URL`: phone notifications
