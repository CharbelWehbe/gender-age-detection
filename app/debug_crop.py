"""Shows the face crop the model receives, and its prediction for several crop sizes.

    python app/debug_crop.py              (webcam)
    python app/debug_crop.py photo.jpg    (a photo)
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import AgeGenderPredictor  # noqa: E402

pred = AgeGenderPredictor()
if len(sys.argv) > 1:
    img = cv2.imread(sys.argv[1])
else:
    cap = cv2.VideoCapture(0)
    for _ in range(20):  # let the camera adjust its exposure first
        ok, img = cap.read()
    cap.release()

faces = pred.detect(img)
if len(faces) == 0:
    sys.exit("No face found - face the camera with good light.")
face = max(faces, key=lambda f: f[2] * f[3])  # the biggest face

tiles = []
base = pred.margin  # the measured value from crop_settings.json
for k in [0.85, 1.0, 1.15]:
    pred.margin = base * k
    crop = pred.align_crop(img, face)
    p, a = pred.predict_crops([crop])
    tag = "  <- measured setting (what the app uses)" if k == 1.0 else ""
    print(f"margin {pred.margin:.2f}: {'Female' if p[0] >= 0.5 else 'Male'} | age {a[0]:.1f}{tag}")
    tile = cv2.resize(crop, (256, 256))
    cv2.putText(tile, f"m={pred.margin:.2f}  age={a[0]:.0f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    tiles.append(tile)
cv2.imwrite("debug_crops.jpg", np.hstack(tiles))
print("Saved debug_crops.jpg")
