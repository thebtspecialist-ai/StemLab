import os
import numpy as np
import torch
from .config import PRETRAINED_DIR, SAMPLE_RATE, N_MELS, EMBEDDING_DIM

_model = None

def _load_panns():
    global _model
    if _model is not None:
        return _model

    from panns_inference import AudioTagging
    os.makedirs(PRETRAINED_DIR, exist_ok=True)

    checkpoint_path = os.path.join(PRETRAINED_DIR, "Cnn14_mAP=0.431.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"PANNs checkpoint not found at {checkpoint_path}.\n"
            "Download it from: https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth\n"
            "and place it in the pretrained/ folder."
        )

    _model = AudioTagging(
        checkpoint_path=checkpoint_path,
        device="cpu"
    )
    return _model

def extract_embeddings(audios: np.ndarray) -> np.ndarray:
    model = _load_panns()
    clipwise_output, embedding = model.inference(audios)
    return embedding.astype(np.float32)