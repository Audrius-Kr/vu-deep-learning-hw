"""
Antra užduotis — mokymas + testo metrikos.

Autorius: žr. `config.py` (AUTHOR_* laukai).

Paleidimas (iš `antra-openimages/`, po `python download_oid_subset.py`):
  pip install -r requirements-antra.txt
  python train.py

Išvestys: `outputs/best.pt`, `outputs/confusion_matrix.png`, `outputs/test_metrics.json`,
`outputs/gallery_embeddings.npz`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    CROPS_TEST_DIR,
    CROPS_TRAIN_DIR,
    LEARNING_RATE,
    METRICS_AVERAGE,
    METRICS_JSON_PATH,
    NUM_EPOCHS,
    NUM_WORKERS,
    OUTPUTS_DIR,
    RANDOM_SEED,
    WEIGHT_DECAY,
)
from dataset import build_transforms
from embeddings import save_gallery_from_train_dir
from model import build_classifier, load_training_checkpoint


def _split_train_val(ds_train: datasets.ImageFolder, ds_eval: datasets.ImageFolder, val_frac: float = 0.1):
    if len(ds_train) != len(ds_eval):
        raise ValueError("Train/eval ImageFolder size mismatch")
    n = len(ds_train)
    n_val = max(1, int(round(n * val_frac)))
    n_train = n - n_val
    g = torch.Generator().manual_seed(RANDOM_SEED)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return Subset(ds_train, train_idx), Subset(ds_eval, val_idx)


@torch.inference_mode()
def evaluate_loader(model: nn.Module, device: torch.device, loader: DataLoader) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ys: list[int] = []
    ps: list[int] = []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).detach().cpu().numpy().tolist()
        ys.extend(y.numpy().tolist())
        ps.extend(pred)
    acc = float(accuracy_score(ys, ps))
    return acc, np.array(ys, dtype=int), np.array(ps, dtype=int)


def _save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], out_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion matrix (test)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="w" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tfms, eval_tfms = build_transforms()
    ds_train_aug = datasets.ImageFolder(str(CROPS_TRAIN_DIR), transform=train_tfms)
    ds_train_eval = datasets.ImageFolder(str(CROPS_TRAIN_DIR), transform=eval_tfms)
    ds_test = datasets.ImageFolder(str(CROPS_TEST_DIR), transform=eval_tfms)

    train_ds, val_ds = _split_train_val(ds_train_aug, ds_train_eval, val_frac=0.1)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )

    idx_to_class = {v: k for k, v in ds_train_aug.class_to_idx.items()}
    num_classes = len(idx_to_class)
    if sorted(idx_to_class[i] for i in range(num_classes)) != sorted(CLASS_NAMES):
        print("Warning: folder class names differ from config.CLASS_NAMES ordering; using ImageFolder mapping.")

    model = build_classifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    best_val = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * y.size(0)
            n_seen += y.size(0)
        train_loss = running / max(1, n_seen)

        val_acc, _, _ = evaluate_loader(model, device, val_loader)
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": ds_train_aug.class_to_idx,
                    "idx_to_class": idx_to_class,
                    "num_classes": num_classes,
                    "best_val_acc": best_val,
                },
                CHECKPOINT_PATH,
            )

    ckpt = load_training_checkpoint(CHECKPOINT_PATH, device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_acc, y_true, y_pred = evaluate_loader(model, device, test_loader)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=METRICS_AVERAGE,
        zero_division=0,
        labels=list(range(num_classes)),
    )

    names = [idx_to_class[i] for i in range(num_classes)]
    _save_confusion_matrix(y_true, y_pred, names, CONFUSION_MATRIX_PATH)

    metrics = {
        "test_accuracy": test_acc,
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "average_type": METRICS_AVERAGE,
        "class_names": names,
        "best_val_accuracy": float(best_val),
        "seconds_train_total": float(time.perf_counter() - t0),
    }
    METRICS_JSON_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    save_gallery_from_train_dir(CHECKPOINT_PATH, CROPS_TRAIN_DIR)
    print(f"Saved checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
