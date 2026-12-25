"""Export the trained checkpoint to ONNX and FAIL if outputs drift from PyTorch.

    python -m dl_model.export_onnx
"""
from __future__ import annotations

import logging

import numpy as np
import onnxruntime as ort
import torch

from common.settings import get_settings
from dl_model.model import build_model

log = logging.getLogger("omniops.export")


def export(atol: float = 1e-4) -> None:
    s = get_settings()
    model = build_model(len(s.labels), pretrained=False)
    model.load_state_dict(torch.load(s.torch_ckpt, map_location="cpu", weights_only=True))
    model.eval()

    dummy = torch.randn(2, 3, 224, 224)
    torch.onnx.export(
        model,
        (dummy,),
        str(s.onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,  # legacy TorchScript exporter: stable for CNNs + dynamic_axes
    )

    sess = ort.InferenceSession(str(s.onnx_path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((4, 3, 224, 224), dtype=np.float32)
    with torch.inference_mode():
        ref = model(torch.from_numpy(x)).numpy()
    out = sess.run(None, {"input": x})[0]
    max_err = float(np.abs(ref - out).max())
    np.testing.assert_allclose(out, ref, rtol=1e-3, atol=atol)
    log.info("exported %s | parity OK, max abs err=%.2e", s.onnx_path, max_err)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    export()
