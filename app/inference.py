"""Face detection + age/gender prediction. Needs only numpy, opencv-python and onnxruntime (no PyTorch).

Pipeline for every image / webcam frame:
  1. YuNet (OpenCV's modern deep-learning face detector) finds faces + 5 landmarks
  2. each face is rotated so the eyes are horizontal and cropped with a margin
     (this mimics the aligned & cropped UTKFace training images)
  3. our ONNX model predicts P(female) and age for all faces in one batch (+ mirrored copy)
  4. for video, predictions are smoothed over time per face so the numbers don't flicker
"""
import math
import os
import urllib.request

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "age_gender.onnx")
DEFAULT_DETECTOR = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")


def ensure_detector(path=DEFAULT_DETECTOR):
    if not os.path.exists(path) or os.path.getsize(path) < 10_000:
        print(f"Downloading YuNet face detector to {path} ...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, path)
    return path


def best_providers():
    """Use the GPU automatically when ONNX Runtime has one (NVIDIA CUDA, Windows DirectML, Apple CoreML)."""
    avail = ort.get_available_providers()
    order = ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in avail]


class AgeGenderPredictor:
    def __init__(self, model_path=DEFAULT_MODEL, detector_path=DEFAULT_DETECTOR,
                 img_size=128, margin=1.55, min_face_score=0.75):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found: {model_path}\nDownload age_gender.onnx from your Google Drive "
                f"(gender-age-detection/exports/) and put it in the app/models/ folder.")
        self.session = ort.InferenceSession(model_path, providers=best_providers())
        self.detector = cv2.FaceDetectorYN.create(ensure_detector(detector_path), "", (320, 320),
                                                  score_threshold=min_face_score)
        self.img_size, self.margin = img_size, margin
        print("ONNX Runtime providers:", self.session.get_providers())

    # ---------------- detection ----------------
    def detect(self, img_bgr, max_side=640):
        h, w = img_bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))  # detect on a smaller copy for speed
        small = cv2.resize(img_bgr, (int(w * s), int(h * s))) if s < 1 else img_bgr
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.copy()
        faces[:, :14] /= s
        return faces

    # ---------------- alignment + crop ----------------
    def align_crop(self, img_bgr, face):
        x, y, w, h = face[:4]
        (rx, ry), (lx, ly) = face[4:6], face[6:8]  # right eye, left eye
        angle = math.degrees(math.atan2(ly - ry, lx - rx))
        cx, cy = x + w / 2, y + h / 2
        side = max(w, h) * self.margin
        size = self.img_size
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, size / side)
        M[0, 2] += size / 2 - cx
        M[1, 2] += size / 2 - cy
        return cv2.warpAffine(img_bgr, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # ---------------- prediction ----------------
    def predict_crops(self, crops_bgr):
        """crops: list of size x size BGR images -> (p_female [N], age [N])."""
        x = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr]).astype(np.float32) / 255.0
        x = x.transpose(0, 3, 1, 2)
        x = np.concatenate([x, x[..., ::-1]], 0)  # + mirrored copies (test-time augmentation)
        p, a = self.session.run(None, {"face": np.ascontiguousarray(x)})
        n = len(crops_bgr)
        return (p[:n] + p[n:]) / 2, (a[:n] + a[n:]) / 2

    def predict(self, img_bgr):
        faces = self.detect(img_bgr)
        if len(faces) == 0:
            return []
        crops = [self.align_crop(img_bgr, f) for f in faces]
        p, a = self.predict_crops(crops)
        return [{"box": f[:4].astype(int).tolist(), "score": float(f[14]),
                 "p_female": float(pi), "age": float(ai), "crop": c}
                for f, pi, ai, c in zip(faces, p, a, crops)]


def label_of(r):
    female = r["p_female"] >= 0.5
    conf = r["p_female"] if female else 1 - r["p_female"]
    return f"{'Female' if female else 'Male'} {conf * 100:.0f}% | Age {r['age']:.0f}"


def draw(img_bgr, results):
    out = img_bgr.copy()
    th = max(1, round(max(out.shape[:2]) / 500))
    for r in results:
        x, y, w, h = r["box"]
        color = (180, 105, 255) if r["p_female"] >= 0.5 else (255, 160, 40)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2 * th)
        text = label_of(r)
        fs = 0.5 * th
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        y0 = max(y - 8 * th, tht + 4)
        cv2.rectangle(out, (x, y0 - tht - 6), (x + tw + 6, y0 + 4), color, -1)
        cv2.putText(out, text, (x + 3, y0), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return out


class FaceSmoother:
    """Tracks faces between video frames (box overlap) and averages their predictions over time."""

    def __init__(self, alpha=0.25, iou_thr=0.3, max_missed=10):
        self.tracks, self.alpha, self.iou_thr, self.max_missed = [], alpha, iou_thr, max_missed

    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a; bx, by, bw, bh = b
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
        inter = ix * iy
        return inter / (aw * ah + bw * bh - inter + 1e-6)

    def update(self, results):
        used = set()
        for r in results:
            best, best_iou = None, self.iou_thr
            for i, t in enumerate(self.tracks):
                iou = self._iou(r["box"], t["box"])
                if i not in used and iou > best_iou:
                    best, best_iou = i, iou
            if best is None:
                self.tracks.append({"box": r["box"], "p_female": r["p_female"], "age": r["age"], "missed": 0})
                used.add(len(self.tracks) - 1)
            else:
                t = self.tracks[best]; used.add(best)
                t["p_female"] += self.alpha * (r["p_female"] - t["p_female"])
                t["age"] += self.alpha * (r["age"] - t["age"])
                t["box"], t["missed"] = r["box"], 0
                r["p_female"], r["age"] = t["p_female"], t["age"]
        for i, t in enumerate(self.tracks):
            if i not in used:
                t["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]
        return results
