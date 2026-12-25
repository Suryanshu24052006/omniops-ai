"""Numpy-only preprocessing shared by training-eval, ONNX inference and Grad-CAM.

One function = no train/serve skew. torch is NOT imported here so the ONNX path stays light.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

IMG_SIZE = 224
RESIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(img: Image.Image) -> np.ndarray:
    """PIL image -> float32 NCHW array of shape (1, 3, 224, 224)."""
    img = img.convert("RGB").resize((RESIZE, RESIZE), Image.Resampling.BILINEAR)
    off = (RESIZE - IMG_SIZE) // 2
    img = img.crop((off, off, off + IMG_SIZE, off + IMG_SIZE))
    arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
