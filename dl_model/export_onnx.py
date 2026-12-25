"""Export the trained checkpoint to ONNX and FAIL if outputs drift from PyTorch.

    python -m dl_model.export_onnx

The graph has two outputs: `logits` and `features` (last conv block, used for torch-free Grad-CAM).
The classifier weights are saved next to it for dl_model.cam.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import onnxruntime as ort
import torch

from common.settings import get_settings
from dl_model.gradcam import GradCAM
from dl_model.model import build_model, gradcam_target_layer

log = logging.getLogger("omniops.export")


class WithFeatures(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.features = model.features  # type: ignore[assignment]
        self.avgpool = model.avgpool    # type: ignore[assignment]
        self.classifier = model.classifier  # type: ignore[assignment]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x)
        logits = self.classifier(torch.flatten(self.avgpool(feats), 1))
        return logits, feats


def export(atol: float = 1e-4) -> None:
    s = get_settings()
    model = build_model(len(s.labels), pretrained=False)
    model.load_state_dict(torch.load(s.torch_ckpt, map_location="cpu", weights_only=True))
    model.eval()
    wrapped = WithFeatures(model).eval()

    torch.onnx.export(
        wrapped,
        (torch.randn(2, 3, 224, 224),),
        str(s.onnx_path),
        input_names=["input"],
        output_names=["logits", "features"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript exporter: stable for CNNs + dynamic_axes
    )
    fc = model.classifier[1].weight.detach().numpy().astype(np.float32)  # (C, 1280)
    np.save(s.cam_weights, fc)

    # Parity is checked on REAL held-out images. Random-noise inputs are out-of-distribution and drive a
    # fine-tuned net to |logits| ~ 1e3, where plain float32 rounding exceeds any sane tolerance.
    from PIL import Image

    from dl_model.cam import cam_from_features
    from dl_model.preprocess import preprocess, softmax

    split = json.loads((s.torch_ckpt.parent / "test_split.json").read_text())["test"][:32]
    sess = ort.InferenceSession(str(s.onnx_path), providers=["CPUExecutionProvider"])
    gc = GradCAM(model, gradcam_target_layer(model))
    max_prob_err, min_corr = 0.0, 1.0
    for path in split:
        img = Image.open(path)
        x = preprocess(img)
        with torch.inference_mode():
            ref = model(torch.from_numpy(x)).numpy()[0]
        out, feats = sess.run(None, {"input": x})
        if int(ref.argmax()) != int(out[0].argmax()):                       # 1) same decision
            raise SystemExit(f"ONNX/PyTorch disagree on {path}")
        max_prob_err = max(max_prob_err, float(np.abs(softmax(ref) - softmax(out[0])).max()))
        ref_cam, idx = gc(img)                                              # 2) CAM == Grad-CAM
        corr = float(np.corrcoef(ref_cam.ravel(), cam_from_features(feats[0], fc, idx).ravel())[0, 1])
        min_corr = min(min_corr, corr)

    log.info("exported %s | %d test images: same argmax, max prob err=%.2e, min CAM/Grad-CAM corr=%.4f",
             s.onnx_path, len(split), max_prob_err, min_corr)
    if max_prob_err > atol or min_corr < 0.99:
        raise SystemExit(f"parity failed: prob err={max_prob_err:.2e}, cam corr={min_corr:.3f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    export()
