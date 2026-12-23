"""UTKFace loading: filename parsing, image cache, train/val/test split, GPU augmentation.

UTKFace file names look like:  [age]_[gender]_[race]_[date&time].jpg.chip.jpg
    gender: 0 = male, 1 = female
    race:   0 = White, 1 = Black, 2 = Asian, 3 = Indian, 4 = Others
"""
import math
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split

GENDERS = ["Male", "Female"]
RACES = ["White", "Black", "Asian", "Indian", "Others"]
MAX_AGE = 100  # a handful of images are labelled 101..116; we clip them to 100

# Age groups used to report an "age accuracy" in addition to the MAE.
FINE_AGE_BINS = [0, 3, 10, 20, 30, 40, 50, 60, 70, 200]
FINE_AGE_NAMES = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
COARSE_AGE_BINS = [0, 13, 30, 55, 200]
COARSE_AGE_NAMES = ["Child (0-12)", "Young (13-29)", "Adult (30-54)", "Senior (55+)"]


def age_to_group(ages, bins):
    """Map ages (array) to the index of the group they fall into."""
    return np.digitize(np.asarray(ages), bins[1:-1], right=False)


# --------------------------------------------------------------------------- #
# 1. Find the images and read the labels from the file names
# --------------------------------------------------------------------------- #
def find_image_folder(root):
    """Return the folder that actually contains the .jpg files (zips often add a sub-folder)."""
    for dirpath, _, files in os.walk(root):
        if sum(f.lower().endswith(".jpg") for f in files) > 100:
            return dirpath
    raise FileNotFoundError(f"No folder with UTKFace .jpg images found under {root}")


def parse_utkface(folder):
    """Read age / gender / race from every file name. Badly named files are skipped."""
    rows, skipped = [], []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(".jpg"):
            continue
        parts = name.split("_")
        try:
            age, gender = int(parts[0]), int(parts[1])
            race = int(parts[2]) if len(parts) >= 4 else -1
        except (ValueError, IndexError):
            skipped.append(name)
            continue
        if gender not in (0, 1) or not (0 < age <= 116):
            skipped.append(name)
            continue
        rows.append({"file": name, "age": min(age, MAX_AGE), "gender": gender, "race": race})
    df = pd.DataFrame(rows)
    print(f"Found {len(df)} valid images, skipped {len(skipped)} badly named files: {skipped[:5]}")
    return df


# --------------------------------------------------------------------------- #
# 2. Decode + resize every image ONCE and keep them in a single numpy array.
#    Training then never touches the slow disk again -> fast epochs on Colab.
# --------------------------------------------------------------------------- #
def _load_resized(path, size):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8)


def prepare_data(zip_path, work_dir="/content/data", cache_path=None, img_size=128):
    """Return (images uint8 [N,H,W,3], labels DataFrame).

    Uses the cache file if it exists, otherwise unzips UTKFace, resizes all images
    and (optionally) saves the cache so the next run takes seconds instead of minutes.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached dataset from {cache_path} ...")
        data = np.load(cache_path, allow_pickle=False)
        df = pd.DataFrame({"file": data["fname"], **{k: data[k] for k in ["age", "gender", "race"]}})
        print(f"Loaded {len(df)} images of size {data['images'].shape[1:]}")
        return data["images"], df

    if not os.path.isdir(work_dir) or not any(True for _ in os.scandir(work_dir)):
        print(f"Unzipping {zip_path} -> {work_dir} ...")
        os.makedirs(work_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(work_dir)
    folder = find_image_folder(work_dir)
    df = parse_utkface(folder)

    print(f"Resizing {len(df)} images to {img_size}x{img_size} (one time only) ...")
    paths = [os.path.join(folder, f) for f in df["file"]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        images = np.stack(list(pool.map(lambda p: _load_resized(p, img_size), paths)))

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, images=images, fname=np.array(df["file"].tolist(), dtype="U"),
                 age=df["age"].to_numpy(), gender=df["gender"].to_numpy(), race=df["race"].to_numpy())
        print(f"Saved cache to {cache_path}")
    return images, df


# --------------------------------------------------------------------------- #
# 3. Reproducible, stratified split (same age/gender mix in every part)
# --------------------------------------------------------------------------- #
def split_indices(df, val_frac=0.15, test_frac=0.15, seed=42):
    strata = age_to_group(df["age"].values, FINE_AGE_BINS) * 2 + df["gender"].values
    counts = np.bincount(strata)
    if counts[counts > 0].min() < 10:  # some age/gender group too small to split -> stratify by gender only
        strata = df["gender"].values
    idx = np.arange(len(df))
    train_idx, rest = train_test_split(idx, test_size=val_frac + test_frac,
                                       stratify=strata, random_state=seed)
    val_idx, test_idx = train_test_split(rest, test_size=test_frac / (val_frac + test_frac),
                                         stratify=strata[rest], random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


# --------------------------------------------------------------------------- #
# 4. Mini-batches straight from the in-memory array (no DataLoader workers needed)
# --------------------------------------------------------------------------- #
class TensorBatches:
    """Iterates over (images uint8 NCHW, gender float, age float) batches on the target device."""

    def __init__(self, images, df, indices, batch_size, shuffle, device):
        self.x = torch.from_numpy(images[indices]).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        self.g = torch.tensor(df["gender"].values[indices], dtype=torch.float32)
        self.a = torch.tensor(df["age"].values[indices], dtype=torch.float32)
        self.batch_size, self.shuffle, self.device = batch_size, shuffle, device
        if device.type == "cuda":
            self.x = self.x.pin_memory()

    def __len__(self):
        return math.ceil(len(self.x) / self.batch_size)

    def __iter__(self):
        order = torch.randperm(len(self.x)) if self.shuffle else torch.arange(len(self.x))
        for i in range(0, len(order), self.batch_size):
            b = order[i:i + self.batch_size]
            yield (self.x[b].to(self.device, non_blocking=True),
                   self.g[b].to(self.device, non_blocking=True),
                   self.a[b].to(self.device, non_blocking=True))


# --------------------------------------------------------------------------- #
# 5. Data augmentation done on the GPU (fast even with Colab's 2 CPU cores)
# --------------------------------------------------------------------------- #
def to_float(x_uint8):
    """uint8 [0,255] -> float [0,1]. The model normalises internally."""
    return x_uint8.float().div_(255.0)


def gpu_augment(x):
    """x: float [N,3,H,W] in [0,1]. Flip, rotation, zoom, shift, colour jitter, grayscale, erasing, webcam effects."""
    n, dev = x.shape[0], x.device

    # horizontal flip (50%)
    flip = torch.rand(n, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    # random affine: rotation +-12 deg, zoom 0.8..1.25, shift +-10%
    # (wide zoom range = the model does not depend on exactly how the face detector crops the face)
    ang = (torch.rand(n, device=dev) * 2 - 1) * math.radians(12)
    scale = torch.empty(n, device=dev).uniform_(0.8, 1.25)
    tx, ty = [(torch.rand(n, device=dev) * 2 - 1) * 0.10 for _ in range(2)]
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # colour jitter: brightness, contrast, saturation (+-25%)
    def rnd(lo, hi):
        return torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)
    x = x * rnd(0.6, 1.3)                       # brightness (incl. darker rooms)
    x = x * (1 + (torch.rand(n, 3, 1, 1, device=dev) * 2 - 1) * 0.08)  # colour cast (warm/cold light)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * rnd(0.75, 1.25) + mean
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - gray) * rnd(0.75, 1.25) + gray
    # 10% fully grayscale (webcams / old photos)
    g = torch.rand(n, device=dev) < 0.10
    x = torch.where(g[:, None, None, None], gray.expand_as(x), x)

    # random erasing: hide a small rectangle (robustness to glasses, hands, masks)
    h, w = x.shape[2:]
    erase = torch.rand(n, device=dev) < 0.25
    eh, ew = (torch.rand(n, device=dev) * 0.3 + 0.1) * h, (torch.rand(n, device=dev) * 0.3 + 0.1) * w
    cy, cx = torch.rand(n, device=dev) * h, torch.rand(n, device=dev) * w
    yy = torch.arange(h, device=dev)[None, :, None]
    xx = torch.arange(w, device=dev)[None, None, :]
    mask = ((yy - cy[:, None, None]).abs() < eh[:, None, None] / 2) & \
           ((xx - cx[:, None, None]).abs() < ew[:, None, None] / 2) & erase[:, None, None]
    x = x.masked_fill(mask[:, None], 0.5)

    return webcam_degrade(x).clamp_(0, 1)


def webcam_degrade(x):
    """Simulate real webcam images: low resolution, blur and sensor noise."""
    n, dev, h = x.shape[0], x.device, x.shape[2]

    # low resolution: shrink to 32..96 px and enlarge back (35% of images)
    low = torch.rand(n, device=dev) < 0.35
    if low.any():
        s = int(torch.randint(32, 97, (1,)).item())
        small = F.interpolate(x[low], size=(s, s), mode="bilinear", antialias=True, align_corners=False)
        x[low] = F.interpolate(small, size=(h, h), mode="bilinear", align_corners=False)

    # gaussian blur, sigma 0.6..1.6 (30% of images)
    blur = torch.rand(n, device=dev) < 0.30
    if blur.any():
        sigma = float(torch.empty(1).uniform_(0.6, 1.6))
        k = torch.arange(7, device=dev, dtype=x.dtype) - 3
        k = torch.exp(-k ** 2 / (2 * sigma ** 2)); k = k / k.sum()
        xb = x[blur]
        xb = F.conv2d(F.pad(xb, (3, 3, 0, 0), mode="reflect"), k.view(1, 1, 1, 7).repeat(3, 1, 1, 1), groups=3)
        xb = F.conv2d(F.pad(xb, (0, 0, 3, 3), mode="reflect"), k.view(1, 1, 7, 1).repeat(3, 1, 1, 1), groups=3)
        x[blur] = xb

    # sensor noise (40% of images)
    noisy = (torch.rand(n, 1, 1, 1, device=dev) < 0.40).float()
    x = x + torch.randn_like(x) * torch.rand(n, 1, 1, 1, device=dev) * 0.05 * noisy
    return x
