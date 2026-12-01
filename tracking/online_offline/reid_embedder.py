#!/usr/bin/env python3
"""
Appearance embedder + team-colour feature extractor (shared by Stage 1 dump)
============================================================================

Two jobs, both computed from the same player crops:

1. **ReID embedding** — runs the exported ResNet-50 TorchScript
   (`reid_resnet50.torchscript`, built by `export_reid.py`) on each crop and
   returns a 2048-d L2-normalized vector. This is the *identity* cue the
   offline merge stage uses to stitch tracklets of the same player back
   together after an occlusion.

2. **Torso colour feature** — a small, illumination-robust hue histogram of
   the jersey region. Appearance embeddings (ImageNet-pretrained) are good at
   telling *people* apart but weak at telling *teams* apart when kits differ
   mainly in colour, so team clustering in Stage 2 leans on this instead.

The embedder is only imported when you actually dump (`track.py --dump ...`),
so plain tracking never pays the torch import cost.
"""

from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Torso colour feature (for team clustering) — pure numpy/OpenCV, no torch
# --------------------------------------------------------------------------- #
HUE_BINS = 16
COLOR_DIM = HUE_BINS + 2   # hue histogram + mean saturation + mean value


def torso_color_feature(crop_bgr: np.ndarray) -> np.ndarray:
    """A jersey-colour descriptor for one player crop.

    We look only at the torso band (upper-middle of the box), convert to HSV,
    drop pitch-green / very dark / very washed-out pixels, then build a
    saturation-weighted hue histogram plus mean S and V. The result is stable
    to lighting and to the exact crop box, which is what team clustering needs.
    """
    h, w = crop_bgr.shape[:2]
    if h < 4 or w < 4:
        return np.zeros(COLOR_DIM, dtype=np.float32)

    # Torso band: skip the head (top 15%) and the legs (bottom 45%), keep the
    # central 60% of the width to avoid neighbouring players bleeding in.
    y0, y1 = int(0.15 * h), int(0.55 * h)
    x0, x1 = int(0.20 * w), int(0.80 * w)
    torso = crop_bgr[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    if torso.size == 0:
        return np.zeros(COLOR_DIM, dtype=np.float32)

    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)          # H:0-179, S/V:0-255
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Mask: drop shadows (V low), grey/white noise (S low) and pitch green.
    green = (hh >= 35) & (hh <= 85) & (ss > 60)
    keep = (vv > 40) & (ss > 40) & (~green)
    if keep.sum() < 8:
        # Fallback: use everything but the very dark pixels.
        keep = vv > 30
        if keep.sum() < 4:
            return np.zeros(COLOR_DIM, dtype=np.float32)

    hue = hh[keep].astype(np.float32)
    sat = ss[keep].astype(np.float32)
    val = vv[keep].astype(np.float32)

    # Saturation-weighted hue histogram (vivid pixels dominate the descriptor).
    hist, _ = np.histogram(hue, bins=HUE_BINS, range=(0, 180), weights=sat)
    s = hist.sum()
    hist = hist / s if s > 0 else hist

    feat = np.concatenate([hist, [sat.mean() / 255.0, val.mean() / 255.0]])
    return feat.astype(np.float32)


# --------------------------------------------------------------------------- #
# ResNet-50 appearance embeddings
# --------------------------------------------------------------------------- #
class ReIDEmbedder:
    """Loads the exported ResNet-50 TorchScript and embeds player crops.

    The TorchScript already bakes in ImageNet normalization and L2-normalizes
    its output (see export_reid.py), so we only have to feed it RGB crops
    resized to `imgsz`x`imgsz` in [0, 1].
    """

    def __init__(self, model_path, device="cpu", imgsz=224, batch=64):
        import torch  # local import: only paid for when dumping

        self.torch = torch
        self.device = device
        self.imgsz = imgsz
        self.batch = batch
        mp = Path(model_path)
        if not mp.exists():
            raise FileNotFoundError(
                f"ReID model not found: {mp}\n"
                f"       Build it with:  python export_reid.py"
            )
        self.model = torch.jit.load(str(mp), map_location=device).eval()
        # Discover the embedding dim with a dummy forward pass.
        with torch.no_grad():
            d = self.model(torch.zeros(1, 3, imgsz, imgsz, device=device))
        self.dim = int(d.shape[1])

    def _prep(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        return rgb.astype(np.float32) / 255.0            # HWC, [0,1]

    def embed_crops(self, crops):
        """crops: list of BGR np.ndarray -> (N, dim) float32, L2-normalized."""
        torch = self.torch
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)

        out = []
        with torch.no_grad():
            for i in range(0, len(crops), self.batch):
                chunk = crops[i:i + self.batch]
                arr = np.stack([self._prep(c) for c in chunk])       # (b,H,W,3)
                t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
                emb = self.model(t).cpu().numpy().astype(np.float32)  # (b,dim)
                out.append(emb)
        return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------- #
# Crop helper
# --------------------------------------------------------------------------- #
def crop_box(frame_bgr: np.ndarray, xyxy, pad=0.0):
    """Clamp a bbox to the frame and return the crop (with optional padding)."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = xyxy
    if pad:
        bw, bh = (x2 - x1), (y2 - y1)
        x1 -= bw * pad; x2 += bw * pad
        y1 -= bh * pad; y2 += bh * pad
    x1 = max(0, int(round(x1))); y1 = max(0, int(round(y1)))
    x2 = min(w, int(round(x2))); y2 = min(h, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_bgr[y1:y2, x1:x2]
