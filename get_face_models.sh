#!/bin/bash
# Run once on the UNO Q (needs internet only for this step; inference is fully offline)
set -e
mkdir -p models && cd models
Z=https://github.com/opencv/opencv_zoo/raw/main/models
wget -nc $Z/face_detection_yunet/face_detection_yunet_2023mar.onnx
wget -nc $Z/face_recognition_sface/face_recognition_sface_2021dec.onnx
ls -lh
python3 -c "import cv2; print('OpenCV', cv2.__version__); cv2.FaceDetectorYN; cv2.FaceRecognizerSF; print('face API OK')"
