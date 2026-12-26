import os
import numpy as np
import soundfile as sf
from .config import DATA_DIR, INSTRUMENT_LABELS, SAMPLE_RATE, CLIP_DURATION

def load_all_samples():
    audios = []
    labels = []
    paths = []
    target_len = int(CLIP_DURATION * SAMPLE_RATE)

    for label in INSTRUMENT_LABELS:
        folder = os.path.join(DATA_DIR, label)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".wav"):
                continue
            path = os.path.join(folder, fname)
            audio, sr = sf.read(path, dtype="float32")
            if sr != SAMPLE_RATE:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            audios.append(audio)
            labels.append(label)
            paths.append(path)

    if not audios:
        raise RuntimeError(
            "No samples found. Record or import audio into data/samples/<label>/ first."
        )
    return np.array(audios, dtype=np.float32), labels, paths

def label_to_index(labels):
    return {l: i for i, l in enumerate(INSTRUMENT_LABELS)}