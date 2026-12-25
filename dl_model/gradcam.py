"""Grad-CAM (Selvaraju et al., 2017) with plain hooks: no extra dependency.

Runs on the PyTorch checkpoint (ONNX has no gradients), only when explain=True.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from dl_model.model import build_model, gradcam_target_layer
from dl_model.preprocess import IMG_SIZE, preprocess


class GradCAM:
    def __init__(self, model: torch.nn.Module, target: torch.nn.Module) -> None:
        self.model = model.eval()
        self._acts: torch.Tensor | None = None
        self._grads: torch.Tensor | None = None
        target.register_forward_hook(self._on_forward)

    def _on_forward(self, _m: torch.nn.Module, _i: tuple, out: torch.Tensor) -> None:
        self._acts = out.detach()
        # Tensor hook avoids full_backward_hook pitfalls with in-place activations.
        out.register_hook(lambda g: setattr(self, "_grads", g.detach()))

    def __call__(self, img: Image.Image, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        x = torch.from_numpy(preprocess(img))
        with torch.enable_grad():
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            logits[0, idx].backward()
        assert self._acts is not None and self._grads is not None
        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # GAP over gradients
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))     # weighted channel sum
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.numpy(), idx


def load_gradcam(ckpt: str, num_classes: int) -> GradCAM:
    model = build_model(num_classes, pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return GradCAM(model, gradcam_target_layer(model))


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    heat = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    heat[..., 0] = cam                      # red = high attribution
    heat[..., 2] = 1.0 - cam                # blue = low
    blended = (1 - alpha) * np.asarray(base, dtype=np.float32) / 255.0 + alpha * heat
    return Image.fromarray((blended.clip(0, 1) * 255).astype(np.uint8))
