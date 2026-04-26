"""
P2a: embedding iš ResNet-18 backbone (prieš fc), L2 norma, cosine top-k paieška.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from config import BATCH_SIZE, GALLERY_EMBEDDINGS_PATH, IMAGE_SIZE, OUTPUTS_DIR, SIMILARITY_TOP_K
from model import backbone_forward_until_embedding, build_classifier, load_training_checkpoint


def _eval_transform():
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def l2_normalize_np(x: np.ndarray, axis: int = 1, eps: float = 1e-12) -> np.ndarray:
    denom = np.linalg.norm(x, axis=axis, keepdims=True) + eps
    return x / denom


@torch.inference_mode()
def compute_embeddings_for_paths(
    model: torch.nn.Module,
    device: torch.device,
    image_paths: list[Path],
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    model.eval()
    tfm = _eval_transform()
    out_list: list[np.ndarray] = []
    batch: list[torch.Tensor] = []
    for p in image_paths:
        with Image.open(p) as im:
            x = tfm(im.convert("RGB"))
        batch.append(x)
        if len(batch) >= batch_size:
            t = torch.stack(batch, dim=0).to(device)
            emb = backbone_forward_until_embedding(model, t).detach().cpu().numpy()
            out_list.append(emb)
            batch.clear()
    if batch:
        t = torch.stack(batch, dim=0).to(device)
        emb = backbone_forward_until_embedding(model, t).detach().cpu().numpy()
        out_list.append(emb)
    return np.concatenate(out_list, axis=0)


def save_gallery_from_train_dir(
    checkpoint_path: Path,
    train_root: Path,
    out_npz: Path | None = None,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sukuria galerijos embedding matricą iš `train_root/**.jpg` (rekursyviai).
    Grąžina (paths_str_array, embeddings_l2_normalized).
    """
    out_npz = out_npz or GALLERY_EMBEDDINGS_PATH
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = load_training_checkpoint(checkpoint_path, dev)
    num_classes = int(ckpt.get("num_classes", 4))
    model = build_classifier(num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)

    paths: list[Path] = sorted(train_root.rglob("*.jpg")) + sorted(train_root.rglob("*.jpeg"))
    if not paths:
        raise FileNotFoundError(f"No images under {train_root}")

    raw = compute_embeddings_for_paths(model, dev, paths)
    normed = l2_normalize_np(raw, axis=1)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        paths=np.array([str(p) for p in paths], dtype=object),
        embeddings=normed.astype(np.float32),
    )
    meta = {"count": len(paths), "dim": int(normed.shape[1])}
    (OUTPUTS_DIR / "gallery_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return np.array([str(p) for p in paths], dtype=object), normed.astype(np.float32)


def load_gallery(npz_path: Path | None = None) -> tuple[list[str], np.ndarray]:
    npz_path = npz_path or GALLERY_EMBEDDINGS_PATH
    z = np.load(npz_path, allow_pickle=True)
    paths = [str(x) for x in z["paths"].tolist()]
    emb = z["embeddings"].astype(np.float32)
    return paths, emb


@torch.inference_mode()
def query_similar_paths(
    model: torch.nn.Module,
    device: torch.device,
    query_image_path: Path,
    gallery_paths: list[str],
    gallery_embeddings: np.ndarray,
    top_k: int = SIMILARITY_TOP_K,
) -> list[tuple[str, float]]:
    """Cosine similarity su jau L2-normalizuota galerija."""
    model.eval()
    tfm = _eval_transform()
    with Image.open(query_image_path) as im:
        x = tfm(im.convert("RGB")).unsqueeze(0).to(device)
    q = backbone_forward_until_embedding(model, x).detach().cpu().numpy()
    q = l2_normalize_np(q, axis=1)
    sims = (gallery_embeddings @ q.reshape(-1)).astype(np.float32)
    k = min(top_k, sims.shape[0])
    idx = np.argpartition(-sims, kth=k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return [(gallery_paths[i], float(sims[i])) for i in idx]

