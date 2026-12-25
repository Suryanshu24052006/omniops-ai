"""Grad-CAM from ONNX outputs, numpy only (no PyTorch at serving time).

EfficientNet-B0's head is  features -> global-average-pool -> (dropout) -> linear.
For that head, d(logit_c)/dA_k[i,j] = w_ck / (H*W) for every location, so Grad-CAM's channel
weights (spatial mean of the gradient) equal w_ck / (H*W). Grad-CAM therefore reduces to
ReLU(sum_k w_ck * A_k) up to a positive constant, which min-max normalisation removes: CAM from the
exported feature maps is exactly Grad-CAM. dl_model.gradcam (PyTorch hooks) is kept as the reference
implementation and agrees to float precision.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from dl_model.preprocess import IMG_SIZE


def cam_from_features(features: np.ndarray, fc_weight: np.ndarray, class_idx: int) -> np.ndarray:
    """features: (K, H, W) last-conv activations; fc_weight: (C, K). Returns (224, 224) in [0, 1]."""
    cam = np.maximum(np.tensordot(fc_weight[class_idx], features, axes=([0], [0])), 0.0)  # (H, W)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    up = Image.fromarray((cam * 255).astype(np.uint8)).resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(up, dtype=np.float32) / 255.0


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    heat = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    heat[..., 0] = cam                      # red = high attribution
    heat[..., 2] = 1.0 - cam                # blue = low
    blended = (1 - alpha) * np.asarray(base, dtype=np.float32) / 255.0 + alpha * heat
    return Image.fromarray((blended.clip(0, 1) * 255).astype(np.uint8))
