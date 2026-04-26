"""
Antra užduotis — konfigūracija (aiškiai pavadinti kintamieji).

Užpildykite autoriaus laukus prieš atsiskaitymą.
"""

from pathlib import Path

# --- Autorius (užduoties reikalavimas) ---
AUTHOR_FIRST_NAME: str = "Vardas"
AUTHOR_LAST_NAME: str = "Pavardė"
AUTHOR_LSP: str = "LSPXXXX"
VARIANT_DESCRIPTION: str = "Pasirinktų klasių rinkinys: Dog, Cat, Car, Bicycle (OpenImages V6)"

# --- Keliai (repo šaknis = aplankas `antra-openimages`) ---
PACKAGE_ROOT: Path = Path(__file__).resolve().parent
DATA_ROOT: Path = PACKAGE_ROOT / "data"
RAW_IMAGES_DIR: Path = DATA_ROOT / "raw_full"
CROPS_TRAIN_DIR: Path = DATA_ROOT / "train"
CROPS_TEST_DIR: Path = DATA_ROOT / "test"
METADATA_PATH: Path = DATA_ROOT / "samples_metadata.csv"
OUTPUTS_DIR: Path = PACKAGE_ROOT / "outputs"
CHECKPOINT_PATH: Path = OUTPUTS_DIR / "best.pt"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
METRICS_JSON_PATH: Path = OUTPUTS_DIR / "test_metrics.json"
GALLERY_EMBEDDINGS_PATH: Path = OUTPUTS_DIR / "gallery_embeddings.npz"

# --- Open Images: pasirinktos klasės (LabelName = MID, boxable) ---
# Šaltinis: class-descriptions-boxable.csv
OID_LABEL_TO_CLASS_NAME: dict[str, str] = {
    "/m/0bt9lr": "Dog",
    "/m/01yrx": "Cat",
    "/m/0k4j": "Car",
    "/m/019w40": "Bicycle",
}

CLASS_NAMES: list[str] = sorted(set(OID_LABEL_TO_CLASS_NAME.values()))
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_NAME_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# --- Duomenų apimtis ---
RANDOM_SEED: int = 42
IMAGES_PER_CLASS_TOTAL: int = 160
TRAIN_FRACTION: float = 0.75
MIN_BBOX_AREA_FRACTION: float = 0.02
MAX_SAMPLES_PER_CHUNK_SCAN: int = 5_000_000

# --- Anotacijų URL (Open Images V6) ---
OID_CLASS_DESCRIPTIONS_URL: str = (
    "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
)
OID_TRAIN_BBOX_ANNOTATIONS_URL: str = (
    "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
)

# --- Vaizdų atsisiuntimas (bandomi keliai) ---
OID_IMAGE_URL_TEMPLATES: tuple[str, ...] = (
    "https://storage.googleapis.com/openimages/v7/images/train/{image_id}.jpg",
    "https://storage.googleapis.com/openimages/v5/train/{image_id}.jpg",
)

# --- Mokymas ---
BACKBONE_NAME: str = "resnet18"
LEARNING_RATE: float = 3e-4
BATCH_SIZE: int = 16
NUM_EPOCHS: int = 12
WEIGHT_DECAY: float = 1e-4
NUM_WORKERS: int = 0
IMAGE_SIZE: int = 224

# --- Metrikos ---
METRICS_AVERAGE: str = "macro"

# --- P2a: panašumas ---
SIMILARITY_TOP_K: int = 8
EMBEDDING_DIM_RESNET18: int = 512

# --- P2b: API ---
API_HOST: str = "127.0.0.1"
API_PORT: int = 8000
