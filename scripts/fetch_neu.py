"""Download NEU-DET and arrange it as data/neu/<class>/*.jpg for dl_model.train.

    python -m scripts.fetch_neu

Source: KeenForgeAI/NEU-DET-corrected on the Hugging Face Hub (modifications CC BY 4.0).
Underlying images: NEU Surface Defect Database, Song & Yan (2013), research use, please cite.
The images are NOT committed to this repository.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from common.settings import get_settings

REPO = "KeenForgeAI/NEU-DET-corrected"


def main(out: Path = Path("data/neu")) -> None:
    labels = get_settings().labels
    src = Path(snapshot_download(REPO, repo_type="dataset", allow_patterns=["images/**"]))
    for label in labels:
        (out / label).mkdir(parents=True, exist_ok=True)
    n = 0
    for img in (src / "images").rglob("*.jpg"):
        label = img.stem.rsplit("_", 1)[0]  # e.g. rolled-in_scale_12 -> rolled-in_scale
        if label not in labels:
            raise SystemExit(f"unexpected class in filename: {img.name}")
        shutil.copy(img, out / label / img.name)
        n += 1
    print(f"copied {n} images into {out}/<class>/")


if __name__ == "__main__":
    main()
