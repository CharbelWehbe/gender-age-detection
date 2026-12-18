"""Web app (runs on YOUR PC): upload a photo, or use your live webcam.

    python app/app.py        ->  open http://127.0.0.1:7860 in your browser
"""
import os
import sys
import time

import cv2
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import AgeGenderPredictor, FaceSmoother, draw, label_of  # noqa: E402

predictor = AgeGenderPredictor()
smoother = FaceSmoother()


def analyse_photo(img_rgb):
    if img_rgb is None:
        return None, "Upload a photo first."
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    results = predictor.predict(bgr)
    if not results:
        return img_rgb, "No face found. Try a clearer, front-facing photo."
    text = "\n".join(f"Face {i + 1}: {label_of(r)}" for i, r in enumerate(results))
    return cv2.cvtColor(draw(bgr, results), cv2.COLOR_BGR2RGB), text


def analyse_frame(frame_rgb):
    if frame_rgb is None:
        return None
    t0 = time.perf_counter()
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    results = smoother.update(predictor.predict(bgr))
    out = draw(bgr, results)
    cv2.putText(out, f"{(time.perf_counter() - t0) * 1000:.0f} ms", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


with gr.Blocks(title="Gender & Age Detection") as demo:
    gr.Markdown("# Gender & Age Detection\nCNN trained from scratch on UTKFace. "
                "Predictions are *apparent* age/gender estimates.")
    with gr.Tab("Upload a photo"):
        with gr.Row():
            inp = gr.Image(sources=["upload", "clipboard"], type="numpy", label="Photo")
            out = gr.Image(label="Result")
        txt = gr.Textbox(label="Predictions", lines=4)
        gr.Button("Analyse", variant="primary").click(analyse_photo, inp, [out, txt])
        inp.upload(analyse_photo, inp, [out, txt])
    with gr.Tab("Live webcam"):
        gr.Markdown("Click the camera icon, allow access, then press **Record** to start live predictions.")
        with gr.Row():
            cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
            live = gr.Image(label="Live prediction")
        cam.stream(analyse_frame, cam, live, stream_every=0.05, concurrency_limit=1)

if __name__ == "__main__":
    demo.launch()
