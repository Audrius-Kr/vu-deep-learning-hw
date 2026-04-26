"""
Parsisiunčia mažą Open Images V6 (train bbox) poaibį: crop pagal bbox, train/test aplankai.

Paleidimas (iš `antra-openimages/`):
  python download_oid_subset.py

Reikalauja interneto. Pirmas paleidimas gali užtrukti (didelis anotacijų CSV).
"""

from __future__ import annotations

import random
import shutil
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from config import (
    CROPS_TEST_DIR,
    CROPS_TRAIN_DIR,
    DATA_ROOT,
    IMAGES_PER_CLASS_TOTAL,
    METADATA_PATH,
    MIN_BBOX_AREA_FRACTION,
    MAX_SAMPLES_PER_CHUNK_SCAN,
    OID_CLASS_DESCRIPTIONS_URL,
    OID_IMAGE_URL_TEMPLATES,
    OID_LABEL_TO_CLASS_NAME,
    OID_TRAIN_BBOX_ANNOTATIONS_URL,
    RANDOM_SEED,
    RAW_IMAGES_DIR,
    TRAIN_FRACTION,
)


def _download_bytes(url: str, dest: Path, timeout: int = 120) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            if r.status_code != 200:
                return False
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        return True
    except OSError:
        return False


def _download_image(image_id: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for template in OID_IMAGE_URL_TEMPLATES:
        url = template.format(image_id=image_id)
        if _download_bytes(url, dest):
            return True
    return False


def _bbox_area(row) -> float:
    return float((row.XMax - row.XMin) * (row.YMax - row.YMin))


def _collect_rows() -> list[dict]:
    target_mids = set(OID_LABEL_TO_CLASS_NAME.keys())
    counts = {m: 0 for m in target_mids}
    rows_out: list[dict] = []
    scanned = 0

    reader = pd.read_csv(
        OID_TRAIN_BBOX_ANNOTATIONS_URL,
        chunksize=200_000,
        low_memory=False,
    )
    for chunk in tqdm(reader, desc="Scanning OID bbox CSV chunks"):
        if all(counts[m] >= IMAGES_PER_CLASS_TOTAL for m in target_mids):
            break
        scanned += len(chunk)
        if scanned > MAX_SAMPLES_PER_CHUNK_SCAN:
            break

        sub = chunk[chunk["LabelName"].isin(target_mids)].copy()
        if sub.empty:
            continue

        if "IsDepiction" in sub.columns:
            dep = pd.to_numeric(sub["IsDepiction"], errors="coerce").fillna(1).astype(int)
            sub = sub[dep == 0]

        if "Confidence" in sub.columns:
            sub = sub[pd.to_numeric(sub["Confidence"], errors="coerce").fillna(0) >= 1]

        for row in sub.itertuples(index=False):
            mid = row.LabelName
            if counts[mid] >= IMAGES_PER_CLASS_TOTAL:
                continue
            area = _bbox_area(row)
            if area < MIN_BBOX_AREA_FRACTION:
                continue

            rows_out.append(
                {
                    "ImageID": row.ImageID,
                    "LabelName": mid,
                    "XMin": float(row.XMin),
                    "XMax": float(row.XMax),
                    "YMin": float(row.YMin),
                    "YMax": float(row.YMax),
                }
            )
            counts[mid] += 1
            if all(counts[m] >= IMAGES_PER_CLASS_TOTAL for m in target_mids):
                break
        if all(counts[m] >= IMAGES_PER_CLASS_TOTAL for m in target_mids):
            break

    if not all(counts[m] >= IMAGES_PER_CLASS_TOTAL for m in target_mids):
        raise RuntimeError(
            f"Nepavyko surinkti pakankamai pavyzdžių per nuskaitytą CSV dalį. "
            f"Surinkta: {counts}. Padidinkite MAX_SAMPLES_PER_CHUNK_SCAN arba sumažinkite IMAGES_PER_CLASS_TOTAL."
        )
    return rows_out


def _split_train_test(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(RANDOM_SEED)
    by_class: dict[str, list[dict]] = {m: [] for m in OID_LABEL_TO_CLASS_NAME}
    for s in samples:
        by_class[s["LabelName"]].append(s)

    train, test = [], []
    for mid, items in by_class.items():
        rng.shuffle(items)
        n_train = int(round(len(items) * TRAIN_FRACTION))
        train.extend(items[:n_train])
        test.extend(items[n_train:])
    return train, test


def _save_crop(image_path: Path, row: dict, out_path: Path) -> None:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        x1 = int(row["XMin"] * w)
        x2 = int(row["XMax"] * w)
        y1 = int(row["YMin"] * h)
        y2 = int(row["YMax"] * h)
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid crop box")
        crop = im.crop((x1, y1, x2, y2))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out_path, quality=92)


def main() -> None:
    random.seed(RANDOM_SEED)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_TEST_DIR.mkdir(parents=True, exist_ok=True)

    desc_path = DATA_ROOT / "class-descriptions-boxable.csv"
    if not desc_path.exists():
        print("Downloading class descriptions...")
        if not _download_bytes(OID_CLASS_DESCRIPTIONS_URL, desc_path):
            raise RuntimeError("Failed to download class descriptions CSV")

    samples = _collect_rows()
    train_rows, test_rows = _split_train_test(samples)

    unique_ids = {r["ImageID"] for r in train_rows + test_rows}
    print(f"Unique images to download: {len(unique_ids)}")

    for image_id in tqdm(sorted(unique_ids), desc="Downloading JPEGs"):
        dest = RAW_IMAGES_DIR / f"{image_id}.jpg"
        ok = _download_image(image_id, dest)
        if not ok:
            raise RuntimeError(f"Failed to download image {image_id}")

    shutil.rmtree(CROPS_TRAIN_DIR, ignore_errors=True)
    shutil.rmtree(CROPS_TEST_DIR, ignore_errors=True)
    CROPS_TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_TEST_DIR.mkdir(parents=True, exist_ok=True)

    meta_records: list[dict] = []
    counter = 0

    def materialize(split: str, rows: list[dict]) -> None:
        nonlocal counter
        base = CROPS_TRAIN_DIR if split == "train" else CROPS_TEST_DIR
        for row in tqdm(rows, desc=f"Saving crops ({split})"):
            class_name = OID_LABEL_TO_CLASS_NAME[row["LabelName"]]
            src = RAW_IMAGES_DIR / f"{row['ImageID']}.jpg"
            counter += 1
            out = base / class_name / f"{row['ImageID']}_{counter}.jpg"
            _save_crop(src, row, out)
            meta_records.append(
                {
                    "split": split,
                    "class_name": class_name,
                    "image_id": row["ImageID"],
                    "path": str(out.relative_to(DATA_ROOT)),
                }
            )

    materialize("train", train_rows)
    materialize("test", test_rows)

    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_records).to_csv(METADATA_PATH, index=False)
    print(f"Done. Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"Elapsed_s={time.perf_counter() - t0:.1f}")
