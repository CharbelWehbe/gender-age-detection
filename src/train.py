"""Training loop with mixed precision, OneCycle learning rate, checkpoint/resume on Google Drive."""
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .dataset import COARSE_AGE_BINS, FINE_AGE_BINS, TensorBatches, age_to_group, gpu_augment, to_float
from .model import AGE_SCALE, AgeGenderNet, count_parameters, normalize


@dataclass
class Config:
    out_dir: str = "/content/drive/MyDrive/gender-age-detection/runs/run1"
    epochs: int = 60
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 5e-4
    age_loss_weight: float = 1.0
    label_smoothing: float = 0.05
    seed: int = 42


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


@torch.no_grad()
def predict(model, batches, tta=True):
    """Returns P(female), predicted age (years), true gender, true age for a whole split."""
    model.eval()
    probs, ages, g_true, a_true = [], [], [], []
    for x, g, a in batches:
        x = normalize(to_float(x))
        with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
            gl, al = model(x)
            if tta:  # test-time augmentation: average with the mirrored face
                gl2, al2 = model(x.flip(3))
                gl, al = (gl + gl2) / 2, (al + al2) / 2
        probs.append(torch.sigmoid(gl.float()).cpu())
        ages.append((al.float() * AGE_SCALE).clamp(1, 100).cpu())
        g_true.append(g.cpu())
        a_true.append(a.cpu())
    return [torch.cat(t).numpy() for t in (probs, ages, g_true, a_true)]


def metrics(prob, age_pred, g_true, a_true):
    return {
        "gender_acc": float(((prob > 0.5) == (g_true > 0.5)).mean()),
        "age_mae": float(np.abs(age_pred - a_true).mean()),
        "age_within5": float((np.abs(age_pred - a_true) <= 5).mean()),
        "age_group9_acc": float((age_to_group(age_pred, FINE_AGE_BINS) == age_to_group(a_true, FINE_AGE_BINS)).mean()),
        "age_group4_acc": float((age_to_group(age_pred, COARSE_AGE_BINS) == age_to_group(a_true, COARSE_AGE_BINS)).mean()),
    }


def train(cfg, images, df, train_idx, val_idx):
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  <-- WARNING: no GPU! In Colab: Runtime > Change runtime type > T4 GPU"))

    train_b = TensorBatches(images, df, train_idx, cfg.batch_size, True, device)
    val_b = TensorBatches(images, df, val_idx, 256, False, device)

    model = AgeGenderNet().to(device).to(memory_format=torch.channels_last)
    print(f"Model parameters: {count_parameters(model) / 1e6:.1f} M (randomly initialised, trained from scratch)")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, epochs=cfg.epochs,
                                                steps_per_epoch=len(train_b), pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_path, best_path = os.path.join(cfg.out_dir, "last.pt"), os.path.join(cfg.out_dir, "best.pt")
    start_epoch, best_score, history = 0, -1e9, []
    if os.path.exists(last_path):  # ---- resume after a Colab disconnect ----
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck["sched"]["total_steps"] != cfg.epochs * len(train_b):
            raise ValueError(f"{last_path} was trained with a different number of epochs. "
                             f"Use the same `epochs`, or a new out_dir (e.g. .../runs/run2) to start a new run.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best_score, history = ck["epoch"] + 1, ck["best_score"], ck["history"]
        print(f"Resuming from epoch {start_epoch + 1} (best score so far {best_score:.3f})")
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0, tot_g, tot_a, n = time.time(), 0.0, 0.0, 0
        for x, g, a in train_b:
            x = normalize(gpu_augment(to_float(x))).contiguous(memory_format=torch.channels_last)
            g_target = g * (1 - cfg.label_smoothing) + 0.5 * cfg.label_smoothing
            with torch.autocast(device_type=device.type, enabled=use_amp):
                gl, al = model(x)
                loss_g = F.binary_cross_entropy_with_logits(gl.float(), g_target)
                loss_a = F.smooth_l1_loss(al.float(), a / AGE_SCALE, beta=0.2)  # ~L1 -> optimises MAE
                loss = loss_g + cfg.age_loss_weight * loss_a
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            bs = x.shape[0]; n += bs
            tot_g += loss_g.item() * bs; tot_a += loss_a.item() * bs

        m = metrics(*predict(model, val_b, tta=False))
        score = m["gender_acc"] * 100 - m["age_mae"]  # one number to pick the best epoch
        row = {"epoch": epoch + 1, "loss_gender": tot_g / n, "loss_age": tot_a / n,
               "lr": sched.get_last_lr()[0], "time_s": time.time() - t0, **m}
        history.append(row)
        is_best = score > best_score
        if is_best:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": m}, best_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_score": best_score,
                    "history": history}, last_path)
        pd.DataFrame(history).to_csv(os.path.join(cfg.out_dir, "history.csv"), index=False)
        print(f"Epoch {epoch + 1:3d}/{cfg.epochs} | loss g {row['loss_gender']:.3f} a {row['loss_age']:.3f} | "
              f"val gender acc {m['gender_acc'] * 100:5.2f}% | age MAE {m['age_mae']:5.2f} y | "
              f"age-group(4) acc {m['age_group4_acc'] * 100:5.2f}% | {row['time_s']:.0f}s" + ("  *best*" if is_best else ""))

    print(f"Done. Best checkpoint: {best_path}")
    return pd.DataFrame(history)


def load_model(path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AgeGenderNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    return model.eval()
