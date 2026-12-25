"""Fit a feature-space out-of-distribution detector.

Softmax confidence is not OOD detection: a fine-tuned CNN happily gives 100% "patches" for a colour
gradient. Instead we embed images with the network's pooled features (1280-d, from the ONNX `features`
output) and measure cosine similarity to per-class training centroids. An image whose best similarity
falls below the threshold is flagged out_of_distribution.

Threshold = 0.9 x the 1st percentile of best-similarity on held-out in-distribution images, so ~99% of
real defects pass with margin. Writes data/models/ood.npz.

    python -m dl_model.fit_ood
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from common.settings import get_settings
from dl_model.preprocess import preprocess

log = logging.getLogger("omniops.ood")


def pooled(sess: ort.InferenceSession, img: Image.Image) -> np.ndarray:
    feats = sess.run(None, {"input": preprocess(img)})[1][0]  # (1280, 7, 7)
    v = feats.mean(axis=(1, 2))
    return v / (np.linalg.norm(v) + 1e-12)


def best_similarity(v: np.ndarray, centroids: np.ndarray) -> float:
    return float((centroids @ v).max())


def synthetic_ood() -> list[Image.Image]:
    """Clearly non-steel probes used only to REPORT separation (not to fit the threshold)."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:200, 0:200]
    grad = np.stack([x * 255 / 200, y * 255 / 200, ((x + y) % 50) * 5], -1).astype(np.uint8)
    checker = (((x // 25) + (y // 25)) % 2 * 255).astype(np.uint8)
    noise = (rng.random((200, 200, 3)) * 255).astype(np.uint8)
    flat = np.full((200, 200, 3), (30, 160, 60), dtype=np.uint8)
    return [Image.fromarray(a) for a in (grad, checker, noise, flat)]


def main(root: Path = Path("data/neu")) -> None:
    s = get_settings()
    sess = ort.InferenceSession(str(s.onnx_path), providers=["CPUExecutionProvider"])
    # Match on file name: split paths were written on whatever OS trained the model (/ vs \\).
    test_names = {Path(t.replace("\\", "/")).name
                  for t in json.loads((s.torch_ckpt.parent / "test_split.json").read_text())["test"]}
    test = [str(p) for lab in s.labels for p in sorted((root / lab).glob("*.jpg")) if p.name in test_names]
    train_by_class: dict[str, list[str]] = {
        lab: [str(p) for p in sorted((root / lab).glob("*.jpg")) if p.name not in test_names] for lab in s.labels}
    assert len(test) == len(test_names) and not set(map(str, test)) & {x for v in train_by_class.values() for x in v}

    centroids = []
    for lab in s.labels:
        vs = np.stack([pooled(sess, Image.open(p)) for p in train_by_class[lab]])
        c = vs.mean(0)
        centroids.append(c / np.linalg.norm(c))
    C = np.stack(centroids).astype(np.float32)

    in_dist = np.array([best_similarity(pooled(sess, Image.open(p)), C) for p in test])
    threshold = float(0.9 * np.percentile(in_dist, 1))
    ood = np.array([best_similarity(pooled(sess, im), C) for im in synthetic_ood()])
    np.savez(s.torch_ckpt.parent / "ood.npz", centroids=C, threshold=threshold)
    log.info("in-dist best-sim: min=%.3f p1=%.3f median=%.3f | synthetic OOD: %s | threshold=%.3f | "
             "in-dist flagged=%d/%d, OOD flagged=%d/%d", in_dist.min(), np.percentile(in_dist, 1),
             np.median(in_dist), np.round(ood, 3).tolist(), threshold,
             int((in_dist < threshold).sum()), len(in_dist), int((ood < threshold).sum()), len(ood))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
