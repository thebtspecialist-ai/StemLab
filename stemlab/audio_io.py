import sounddevice as sd
import numpy as np
import soundfile as sf
import os
from .config import SAMPLE_RATE, CLIP_DURATION, DATA_DIR

def list_input_devices():
    devices = sd.query_devices()
    inputs = []
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            inputs.append((i, d["name"], d["max_input_channels"], d["default_samplerate"]))
    return inputs

def record_sample(label: str, duration: float = CLIP_DURATION, device=None):
    os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)
    dev_name = "default"
    if device is not None:
        info = sd.query_devices(device)
        dev_name = info["name"]
    print(f"Recording {duration}s for '{label}' on [{dev_name}]... play/sing now.")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device
    )
    sd.wait()
    audio = audio.flatten()
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95
    existing = [f for f in os.listdir(os.path.join(DATA_DIR, label)) if f.endswith(".wav")]
    idx = len(existing)
    path = os.path.join(DATA_DIR, label, f"{label}_{idx:04d}.wav")
    sf.write(path, audio, SAMPLE_RATE)
    print(f"Saved: {path}")
    return path

def import_audio_file(label: str, filepath: str):
    import librosa
    audio, sr = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
    target_len = int(CLIP_DURATION * SAMPLE_RATE)
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95
    os.makedirs(os.path.join(DATA_DIR, label), exist_ok=True)
    existing = [f for f in os.listdir(os.path.join(DATA_DIR, label)) if f.endswith(".wav")]
    idx = len(existing)
    path = os.path.join(DATA_DIR, label, f"{label}_imported_{idx:04d}.wav")
    sf.write(path, audio, SAMPLE_RATE)
    print(f"Imported: {path}")
    return path