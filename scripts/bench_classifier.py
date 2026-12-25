"""CPU latency: PyTorch eager vs ONNX Runtime, batch 1, on held-out images. Writes data/models/bench.json.

    python -m scripts.bench_classifier
"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import torch
from PIL import Image

from common.settings import get_settings
from dl_model.inference import OnnxClassifier
from dl_model.model import build_model
from dl_model.preprocess import preprocess


def _p(xs: list[float], q: int) -> float:
    return round(float(np.percentile(xs, q)), 2)


def main(n: int = 100, warmup: int = 10, threads: int = 1) -> None:
    s = get_settings()
    paths = json.loads((s.torch_ckpt.parent / "test_split.json").read_text())["test"]
    imgs = [preprocess(Image.open(paths[i % len(paths)])) for i in range(n + warmup)]

    torch.set_num_threads(threads)
    model = build_model(len(s.labels), pretrained=False)
    model.load_state_dict(torch.load(s.torch_ckpt, map_location="cpu", weights_only=True))
    model.eval()
    onnx = OnnxClassifier(s.onnx_path, s.labels, threads=threads)

    def time_it(fn) -> list[float]:  # noqa: ANN001
        out = []
        for i, x in enumerate(imgs):
            t0 = time.perf_counter()
            fn(x)
            if i >= warmup:
                out.append((time.perf_counter() - t0) * 1000)
        return out

    with torch.inference_mode():
        pt = time_it(lambda x: model(torch.from_numpy(x)))
    ox = time_it(lambda x: onnx._sess.run(None, {onnx._input: x}))
    res = {"threads": threads, "n": n, "cpu": platform.processor() or platform.machine(),
           "pytorch_p50_ms": _p(pt, 50), "pytorch_p95_ms": _p(pt, 95),
           "onnx_p50_ms": _p(ox, 50), "onnx_p95_ms": _p(ox, 95),
           "speedup_p50": round(float(np.median(pt) / np.median(ox)), 2)}
    (s.torch_ckpt.parent / "bench.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
