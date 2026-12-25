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
    # Feature-space OOD check: cosine similarity to the nearest training-class centroid.
    ood_similarity: float | None = None
    out_of_distribution: bool = False
    latency_ms: float


class OnnxClassifier:
    def __init__(self, onnx_path: Path, labels: tuple[str, ...], threads: int = 2, low_conf: float = 0.5,
                 cam_weights: Path | None = None, ood_path: Path | None = None) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model missing: {onnx_path} (run dl_model.export_onnx)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_cpu_mem_arena = False  # lower steady-state RAM on small hosts
        self._sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self._input = self._sess.get_inputs()[0].name
        out_dim = self._sess.get_outputs()[0].shape[-1]
        if isinstance(out_dim, int) and out_dim != len(labels):
            raise ValueError(f"model has {out_dim} outputs but {len(labels)} labels configured")
        self.labels = labels
        self.low_conf = low_conf
        self._fc = np.load(cam_weights) if cam_weights and cam_weights.exists() else None
        self._ood: tuple[np.ndarray, float] | None = None
        if ood_path and ood_path.exists():
            z = np.load(ood_path)
            self._ood = (z["centroids"], float(z["threshold"]))

    def predict(self, img: Image.Image, k: int = 3) -> Prediction:
        x = preprocess(img)
        t0 = time.perf_counter()
        outputs = self._sess.run(None, {self._input: x})
        latency_ms = (time.perf_counter() - t0) * 1000
        logits = outputs[0][0]
        ood_sim, is_ood = None, False
        if self._ood is not None and len(outputs) > 1:
            v = outputs[1][0].mean(axis=(1, 2))
            ood_sim = float((self._ood[0] @ (v / (np.linalg.norm(v) + 1e-12))).max())
            is_ood = ood_sim < self._ood[1]
        probs = softmax(logits)
        order = np.argsort(-probs)[:k]
        best = int(order[0])
        return Prediction(
            label=self.labels[best],
            confidence=float(probs[best]),
            top_k=[LabelScore(label=self.labels[int(i)], prob=float(probs[i])) for i in order],
            low_confidence=float(probs[best]) < self.low_conf,
            ood_similarity=None if ood_sim is None else round(ood_sim, 4),
            out_of_distribution=is_ood,
            latency_ms=round(latency_ms, 2),
        )

    def explain(self, img: Image.Image, class_idx: int) -> np.ndarray:
        """Grad-CAM heatmap (224x224, [0,1]) for class_idx; torch-free, see dl_model.cam."""
        from dl_model.cam import cam_from_features
        if self._fc is None:
            raise RuntimeError("CAM weights missing (re-run dl_model.export_onnx)")
        feats = self._sess.run(None, {self._input: preprocess(img)})[1][0]
        return cam_from_features(feats, self._fc, class_idx)
