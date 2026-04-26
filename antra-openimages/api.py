"""
P2b: FastAPI + statinė UI (`static/index.html`).

Paleidimas (iš `antra-openimages/`):
  uvicorn api:app --reload --host 127.0.0.1 --port 8000

Naršyklė: http://127.0.0.1:8000/static/index.html
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms

from config import CHECKPOINT_PATH, GALLERY_EMBEDDINGS_PATH, IMAGE_SIZE, PACKAGE_ROOT, SIMILARITY_TOP_K
from embeddings import load_gallery, query_similar_paths
from model import build_classifier, load_training_checkpoint

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL: torch.nn.Module | None = None
_CLASS_NAMES: list[str] | None = None
_EVAL_TFM = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)

_GALLERY_PATHS: list[str] | None = None
_GALLERY_EMB_NPY: np.ndarray | None = None


def _load_model() -> None:
    global _MODEL, _CLASS_NAMES
    if _MODEL is not None:
        return
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT_PATH}. Run `python train.py` first.")
    ckpt = load_training_checkpoint(CHECKPOINT_PATH, _DEVICE)
    num_classes = int(ckpt["num_classes"])
    idx_to_class = ckpt["idx_to_class"]
    if isinstance(idx_to_class, dict):
        idx_to_class = {int(k): v for k, v in idx_to_class.items()}
    _CLASS_NAMES = [idx_to_class[i] for i in range(num_classes)]
    model = build_classifier(num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(_DEVICE)
    model.eval()
    _MODEL = model


def _load_gallery() -> None:
    global _GALLERY_PATHS, _GALLERY_EMB_NPY
    if _GALLERY_PATHS is not None and _GALLERY_EMB_NPY is not None:
        return
    if not GALLERY_EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Missing gallery: {GALLERY_EMBEDDINGS_PATH}. Run `python train.py` first.")
    paths, emb = load_gallery(GALLERY_EMBEDDINGS_PATH)
    _GALLERY_PATHS = paths
    _GALLERY_EMB_NPY = emb


app = FastAPI(title="Antra OpenImages classifier")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = PACKAGE_ROOT / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.on_event("startup")
def _startup() -> None:
    global _GALLERY_PATHS, _GALLERY_EMB_NPY
    _load_model()
    try:
        _load_gallery()
    except FileNotFoundError:
        _GALLERY_PATHS = None
        _GALLERY_EMB_NPY = None


@app.get("/health")
def health() -> dict:
    return {"ok": True, "device": str(_DEVICE), "gallery_ready": _GALLERY_PATHS is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    _load_model()
    assert _MODEL is not None and _CLASS_NAMES is not None
    raw = await file.read()
    with Image.open(io.BytesIO(raw)) as im:
        x = _EVAL_TFM(im.convert("RGB")).unsqueeze(0).to(_DEVICE)
    with torch.inference_mode():
        logits = _MODEL(x)
        prob = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()
    pred_i = int(max(range(len(prob)), key=lambda i: prob[i]))
    return JSONResponse(
        {
            "predicted_class": _CLASS_NAMES[pred_i],
            "predicted_index": pred_i,
            "probabilities": {_CLASS_NAMES[i]: float(prob[i]) for i in range(len(_CLASS_NAMES))},
        }
    )


@app.post("/similarity")
async def similarity(
    file: UploadFile = File(...),
    top_k: int = Query(default=SIMILARITY_TOP_K, ge=1, le=50),
) -> JSONResponse:
    _load_model()
    if _GALLERY_PATHS is None or _GALLERY_EMB_NPY is None:
        raise HTTPException(status_code=503, detail="Gallery not built. Run training first.")
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    try:
        pairs = query_similar_paths(
            _MODEL,
            _DEVICE,
            tmp_path,
            _GALLERY_PATHS,
            _GALLERY_EMB_NPY,
            top_k=top_k,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    return JSONResponse({"matches": [{"path": p, "cosine_similarity": s} for p, s in pairs]})


@app.get("/")
def root() -> dict:
    return {"message": "Open `http://127.0.0.1:8000/static/index.html` for UI."}
