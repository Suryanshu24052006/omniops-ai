"""Fine-tune EfficientNet-B0 on NEU-DET style folders: <root>/<label>/*.jpg

    python -m dl_model.train --data-root data/neu --epochs 15
Writes the best checkpoint (by val accuracy) to settings.torch_ckpt and the held-out
test indices to data/models/test_split.json so evals never see training images.
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from common.settings import get_settings
from dl_model.model import build_model
from dl_model.preprocess import IMG_SIZE, MEAN, RESIZE, STD

log = logging.getLogger("omniops.train")


def _to_rgb(im):  # module-level (not a lambda) so DataLoader workers can pickle it on Windows
    return im.convert("RGB")


def _transforms(train: bool) -> transforms.Compose:
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN.tolist(), STD.tolist())]
    if train:
        aug = [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.2, 0.2),
        ]
        return transforms.Compose([transforms.Lambda(_to_rgb), *aug, *norm])
    # Must mirror dl_model.preprocess exactly.
    return transforms.Compose([
        transforms.Lambda(_to_rgb),
        transforms.Resize((RESIZE, RESIZE)),
        transforms.CenterCrop(IMG_SIZE),
        *norm,
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    torch.manual_seed(args.seed)

    # Two dataset objects over the same files so train/val get different transforms.
    train_ds = datasets.ImageFolder(args.data_root, transform=_transforms(True))
    eval_ds = datasets.ImageFolder(args.data_root, transform=_transforms(False))
    if tuple(train_ds.classes) != s.labels:
        raise SystemExit(f"Folder classes {train_ds.classes} != settings.labels {s.labels}")

    idx = np.random.default_rng(args.seed).permutation(len(train_ds))
    n_val = n_test = int(0.15 * len(idx))
    val_idx, test_idx, train_idx = idx[:n_val], idx[n_val : n_val + n_test], idx[n_val + n_test :]

    dl_train = DataLoader(Subset(train_ds, train_idx.tolist()), args.batch_size, shuffle=True, num_workers=2)
    dl_val = DataLoader(Subset(eval_ds, val_idx.tolist()), args.batch_size, num_workers=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(len(s.labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    best = 0.0
    s.torch_ckpt.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(x), y).backward()
            opt.step()
        sched.step()

        model.eval()
        correct = total = 0
        with torch.inference_mode():
            for x, y in dl_val:
                pred = model(x.to(device)).argmax(1).cpu()
                correct += int((pred == y).sum())
                total += len(y)
        acc = correct / max(total, 1)
        log.info("epoch=%d val_acc=%.4f", epoch, acc)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), s.torch_ckpt)

    split_file = s.torch_ckpt.parent / "test_split.json"
    split_file.write_text(json.dumps({"test": [train_ds.samples[i][0] for i in test_idx]}, indent=1))

    # Held-out test accuracy with the best checkpoint (test images never seen in train/val selection).
    model.load_state_dict(torch.load(s.torch_ckpt, map_location=device, weights_only=True))
    model.eval()
    n_cls = len(s.labels)
    confusion = np.zeros((n_cls, n_cls), dtype=int)
    with torch.inference_mode():
        for x, y in DataLoader(Subset(eval_ds, test_idx.tolist()), args.batch_size):
            pred = model(x.to(device)).argmax(1).cpu().numpy()
            for t, p in zip(y.numpy(), pred, strict=True):
                confusion[t, p] += 1
    metrics = {
        "test_accuracy": float(np.trace(confusion) / confusion.sum()),
        "val_accuracy": best,
        "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "epochs": args.epochs, "seed": args.seed,
        "per_class_recall": {lab: float(confusion[i, i] / max(confusion[i].sum(), 1))
                             for i, lab in enumerate(s.labels)},
        "confusion": confusion.tolist(),
    }
    (s.torch_ckpt.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("best val_acc=%.4f test_acc=%.4f -> %s", best, metrics["test_accuracy"], s.torch_ckpt)


if __name__ == "__main__":
    main()
