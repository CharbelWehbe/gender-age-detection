"""Fastest live demo: a desktop window reading your webcam directly with OpenCV (30+ FPS on a normal CPU).

    python app/live_cam.py            (press Q to quit, S to save a screenshot)
    python app/live_cam.py --camera 1 (use another camera)
"""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import AgeGenderPredictor, FaceSmoother, draw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    predictor, smoother = AgeGenderPredictor(), FaceSmoother()
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {args.camera}. Is another app (Zoom, Teams, the browser) using it?")

    fps, t_prev = 0.0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view, feels natural
        out = draw(frame, smoother.update(predictor.predict(frame)))
        t = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6); t_prev = t
        cv2.putText(out, f"{fps:.0f} FPS  (Q = quit, S = screenshot)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow("Gender & Age Detection", out)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            name = f"screenshot_{int(time.time())}.jpg"
            cv2.imwrite(name, out); print("Saved", name)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
