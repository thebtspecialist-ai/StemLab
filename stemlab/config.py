import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "samples")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PRETRAINED_DIR = os.path.join(BASE_DIR, "pretrained")

SAMPLE_RATE = 32000
CLIP_DURATION = 5.0          # changed from 3.0 -> 5.0 seconds
N_MELS = 64
EMBEDDING_DIM = 2048

CONFIDENCE_THRESHOLD = 0.60

INSTRUMENT_LABELS = [
    "piano", "keyboard", "drums", "bass",
    "guitar_acoustic", "guitar_electric", "vocals"
]

def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PRETRAINED_DIR, exist_ok=True)
    for label in INSTRUMENT_LABELS:
        os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)