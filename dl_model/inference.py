"""Serving path: ONNX Runtime only (no torch import) -> small, fast, deterministic."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from dl_model.preprocess import preprocess, softmax


class LabelScore(BaseModel):
    model_config = ConfigDict(frozen=True)
    label: str
    prob: float = Field(ge=0.0, le=1.0)


class Prediction(BaseModel):
    model_config = ConfigDict(frozen=True)
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_k: list[LabelScore]
    low_confidence: bool
    latency_ms: float


class OnnxClassifier:
    def __init__(self, onnx_path: Path, labels: tuple[str, ...], threads: int = 2, low_conf: float = 0.5) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model missing: {onnx_path} (run dl_model.export_onnx)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        out_dim = self._sess.get_outputs()[0].shape[-1]
        if isinstance(out_dim, int) and out_dim != len(labels):
            raise ValueError(f"model has {out_dim} outputs but {len(labels)} labels configured")
        self.labels = labels
        self.low_conf = low_conf

    def predict(self, img: Image.Image, k: int = 3) -> Prediction:
        x = preprocess(img)
        t0 = time.perf_counter()
        logits = self._sess.run(None, {self._input: x})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000
        probs = softmax(logits)
        order = np.argsort(-probs)[:k]
        best = int(order[0])
        return Prediction(
            label=self.labels[best],
            confidence=float(probs[best]),
            top_k=[LabelScore(label=self.labels[int(i)], prob=float(probs[i])) for i in order],
            low_confidence=float(probs[best]) < self.low_conf,
            latency_ms=round(latency_ms, 2),
        )
