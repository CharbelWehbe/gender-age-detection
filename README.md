# Gender & Age Detection (CNN trained from scratch)

Predicts the **gender** and **approximate age** of people from face images, using a convolutional neural
network **trained from zero** (random initial weights, no pretrained model) on the
[UTKFace](https://susanqq.github.io/UTKFace/) dataset (23,708 face images labelled with age, gender and race).

Final demo: **upload a photo** or use your **live webcam** to get predictions in real time.

| | |
|---|---|
| Learning algorithm | Supervised deep learning: Convolutional Neural Network (ResNet-style with Squeeze-and-Excitation), multi-task |
| Outputs | Gender → binary classification (sigmoid, binary cross-entropy) · Age → regression in years (Smooth-L1 ≈ MAE) |
| Training | From scratch (He init), AdamW, One-Cycle LR, mixed precision, GPU data augmentation, early "best" checkpoint |
| Data split | 70% train / 15% validation / 15% test, stratified by age group and gender, seed 42 |
| Live inference | YuNet face detector (OpenCV DNN) → eye alignment → ONNX Runtime → temporal smoothing · UI in Gradio or OpenCV |
| Tools | Python, PyTorch, Google Colab (T4 GPU), Google Drive, GitHub, ONNX, OpenCV, Gradio |

## Results (test set — fill in after training)

| Metric | Value |
|---|---|
| Gender accuracy | 93.42 % |
| Age MAE (mean absolute error) | 4.93 years years |
| Age accuracy, 4 groups (child / young / adult / senior) | 76.24 % |
| Age within ±5 years | 63.79 % |

---

## How the model works

```
face 128x128x3
  └─ stem: 2 conv layers (stride 2)                    -> 64x64
  └─ 4 stages x 2 residual blocks (64,128,256,512 ch)  -> 4x4
  └─ global average pooling + dropout                  -> 512 features
        ├─ gender head: Linear(512→1) + sigmoid       -> P(female)
        └─ age head:    Linear(512→256)→ReLU→Linear(256→1) -> age
loss = BCE(gender) + SmoothL1(age/10)
```

**Why these choices**
- **Residual connections** let a deep network train from scratch without vanishing gradients.
- **One network, two heads** (multi-task): gender and age share the face features → faster, and each task helps the other.
- **Age as regression** (not classification) because age is a continuous number; we report MAE in years, plus
  "accuracy" on age groups.
- **Strong data augmentation** (flips, rotations, zoom, colour, grayscale, random erasing) is essential when training
  from scratch on ~16k training images, to avoid over-fitting.

---

## Project structure

```
gender-age-detection/
├── notebooks/
│   ├── 01_data_exploration.ipynb      # look at the data, statistics, split
│   ├── 02_train.ipynb                 # train the CNN on Colab GPU
│   └── 03_evaluate_and_export.ipynb   # test metrics, plots, ONNX export, try your photos
├── src/
│   ├── dataset.py      # read labels from file names, image cache, split, augmentation
│   ├── model.py        # the CNN (from scratch)
│   ├── train.py        # training loop, metrics, checkpoints + resume
│   └── export_onnx.py  # PyTorch -> ONNX
├── app/
│   ├── inference.py    # face detection + alignment + prediction + smoothing
│   ├── app.py          # Gradio web app: upload photo / live webcam
│   ├── live_cam.py     # fastest live webcam window (OpenCV)
│   └── models/         # put age_gender.onnx here (not stored on GitHub)
├── requirements.txt        # Colab
└── requirements-app.txt    # your PC
```

---

## Step-by-step guide

### Step 1 — Put the dataset in Google Drive (once)
1. On your PC, right-click the `UTKFace` folder → **Compress / Send to → Compressed (zipped) folder** → `UTKFace.zip`.
2. Open [drive.google.com](https://drive.google.com) → **New → New folder** → name it `gender-age-detection`.
3. Open that folder and drag `UTKFace.zip` into it. Wait until the upload finishes.

Result: `My Drive/gender-age-detection/UTKFace.zip`

### Step 2 — Open a notebook in Colab directly from GitHub
1. Go to [colab.research.google.com](https://colab.research.google.com) → **File → Open notebook → GitHub** tab.
2. Type your GitHub username, choose the repository `gender-age-detection`, click a notebook (start with `01_...`).
3. In the first cell, replace `YOUR_GITHUB_USERNAME` with your username.
4. **Runtime → Run all.** Allow Google Drive access when asked.

The first cell copies the code from GitHub (`git clone`) and connects Drive. The repository must be **public**
for this to work (GitHub → repo → Settings → *Change visibility*).

### Step 3 — Train (notebook `02_train.ipynb`)
1. **Runtime → Change runtime type → T4 GPU → Save** (important: on CPU training would take many hours).
2. **Runtime → Run all.**
3. Each epoch prints validation gender accuracy and age MAE. Checkpoints go to
   `My Drive/gender-age-detection/runs/run2/`. If Colab disconnects, just **Run all** again: it resumes.

### Step 4 — Evaluate & export (notebook `03_evaluate_and_export.ipynb`)
Run all cells. You get the test-set results (copy them into the table above), plots, a fairness check,
and the files `exports/age_gender.onnx` + `exports/crop_settings.json` in your Drive. You can also try an uploaded photo or a
webcam snapshot directly in Colab.

### Step 5 — Save notebook changes back to GitHub
In Colab: **File → Save a copy in GitHub** → pick the repo, keep the same file path, write a commit message
(e.g. "Add training results") → OK. Notebooks with their outputs (plots, scores) are perfect for your report.

### Step 6 — Run the live app on your PC
Colab is a remote server and cannot stream your webcam in real time, so the live demo runs on your PC.

1. Install **Python 3.11 or 3.12** from [python.org](https://www.python.org/downloads/) (tick *Add Python to PATH*).
2. Get the code: GitHub repo page → green **Code** button → **Download ZIP** → unzip.
   (Or, if you installed Git: `git clone https://github.com/<you>/gender-age-detection.git`.)
3. Download **`age_gender.onnx` and `crop_settings.json`** from Google Drive (`gender-age-detection/exports/`)
   and put both in `app/models/`. The second file tells the app how to crop faces exactly like the training photos.
4. Open a terminal in the project folder and run:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements-app.txt
   ```
5. Start the app:
   ```bash
   python app/app.py               # web app -> open http://127.0.0.1:7860  (Upload tab + Live webcam tab)
   python app/live_cam.py          # fastest: desktop window, press Q to quit
   ```
   The face-detector model (YuNet, ~230 KB) is downloaded automatically the first time.

---

## Limitations & ethics
- The model estimates **apparent** age and gender from appearance; it cannot know a person's real age or identity.
  UTKFace only has binary gender labels.
- Accuracy differs between age groups and ethnicities (see the fairness check in notebook 03).
- Applications such as targeted marketing must respect consent and privacy law (e.g. GDPR).
- UTKFace is for **non-commercial research only**; the dataset and the trained weights are not stored in this repo.
